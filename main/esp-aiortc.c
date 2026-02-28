/*
 * ESP32-S3 Korvo 2 <-> Python aiortc WebRTC Audio Link
 *
 * Bidirectional G711A audio over WebRTC with custom HTTP signaling.
 * ESP32 is CONTROLLING (creates offer), Python is CONTROLLED (creates answer).
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"

#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "esp_http_client.h"
#include "cJSON.h"

#include "esp_peer.h"
#include "esp_peer_default.h"
#include "esp_codec_dev.h"
#include "bsp/esp-bsp.h"

/* ───────────────────────── Configuration ───────────────────────── */

static const char *TAG = "AIORTC";

#define SAMPLE_RATE       8000
#define FRAME_MS          20
#define FRAME_SAMPLES     (SAMPLE_RATE * FRAME_MS / 1000)   /* 160 */
#define G711A_FRAME_BYTES FRAME_SAMPLES                      /* 160 */
#define PCM16_FRAME_BYTES (FRAME_SAMPLES * 2)                /* 320 */
#define STEREO_PCM_BYTES  (FRAME_SAMPLES * 2 * 2)           /* 640 */

#define WIFI_CONNECTED_BIT BIT0

/* ──────────────────────── G.711 A-law codec ───────────────────── */

static const int seg_aend[8] = {
    0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF
};

static int seg_search(int val, const int *table, int size)
{
    for (int i = 0; i < size; i++) {
        if (val <= table[i])
            return i;
    }
    return size;
}

static uint8_t pcm16_to_alaw(int16_t pcm_val)
{
    int mask, seg;
    unsigned char aval;

    pcm_val >>= 3;               /* 16-bit -> 13-bit */
    if (pcm_val >= 0) {
        mask = 0xD5;
    } else {
        mask = 0x55;
        pcm_val = -pcm_val - 1;
    }

    seg = seg_search(pcm_val, seg_aend, 8);
    if (seg >= 8)
        return (unsigned char)(0x7F ^ mask);

    if (seg < 2)
        aval = (pcm_val >> 1) & 0x0F;
    else
        aval = (pcm_val >> seg) & 0x0F;

    return (unsigned char)((seg << 4) | aval) ^ mask;
}

static int16_t alaw_to_pcm16(uint8_t a_val)
{
    int t, seg;

    a_val ^= 0x55;
    t   = (a_val & 0x0F) << 4;
    seg = ((unsigned)a_val & 0x70) >> 4;

    switch (seg) {
    case 0:  t += 8;     break;
    case 1:  t += 0x108; break;
    default: t += 0x108; t <<= (seg - 1); break;
    }
    return (a_val & 0x80) ? t : -t;
}

/* ──────────────────────────── Globals ──────────────────────────── */

static esp_peer_handle_t      peer_handle  = NULL;
static esp_codec_dev_handle_t spk_dev      = NULL;
static esp_codec_dev_handle_t mic_dev      = NULL;
static EventGroupHandle_t     wifi_events  = NULL;
static QueueHandle_t          sig_tx_queue = NULL;   /* outgoing signaling msgs */
static volatile bool          peer_connected = false;
static volatile bool          running        = true;

/* Signaling message for the queue */
typedef struct {
    esp_peer_msg_type_t type;
    char               *data;   /* heap-allocated, null-terminated */
    int                 size;
} sig_msg_t;

/* ─────────────────────────── WiFi STA ─────────────────────────── */

static void wifi_event_handler(void *arg, esp_event_base_t base,
                               int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "WiFi disconnected, reconnecting...");
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *evt = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "Got IP: " IPSTR, IP2STR(&evt->ip_info.ip));
        xEventGroupSetBits(wifi_events, WIFI_CONNECTED_BIT);
    }
}

static void wifi_init(void)
{
    wifi_events = xEventGroupCreate();

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_event_handler, NULL, NULL));

    wifi_config_t wifi_cfg = {
        .sta = {
            .ssid     = CONFIG_WIFI_SSID,
            .password = CONFIG_WIFI_PASSWORD,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_LOGI(TAG, "WiFi STA init done, connecting to %s ...", CONFIG_WIFI_SSID);
}

/* ─────────────────────── Audio hardware init ──────────────────── */

static void audio_init(void)
{
    /* BSP auto-inits I2C, I2S, ES8311 (speaker), ES7210 (mic) */
    spk_dev = bsp_audio_codec_speaker_init();
    mic_dev = bsp_audio_codec_microphone_init();
    if (!spk_dev || !mic_dev) {
        ESP_LOGE(TAG, "Audio codec init failed!");
        return;
    }

    esp_codec_dev_sample_info_t fs = {
        .sample_rate    = SAMPLE_RATE,
        .channel        = 2,   /* I2S bus is stereo */
        .bits_per_sample = 16,
    };
    ESP_ERROR_CHECK(esp_codec_dev_open(spk_dev, &fs));
    ESP_ERROR_CHECK(esp_codec_dev_open(mic_dev, &fs));
    ESP_ERROR_CHECK(esp_codec_dev_set_out_vol(spk_dev, 100));

    ESP_LOGI(TAG, "Audio init done: %d Hz stereo I2S", SAMPLE_RATE);
}

/* ──────────────────── HTTP signaling helpers ───────────────────── */

/* HTTP event handler to capture response body */
typedef struct {
    char *buf;
    int   len;
    int   cap;
} http_resp_t;

static esp_err_t http_evt_handler(esp_http_client_event_t *evt)
{
    http_resp_t *r = (http_resp_t *)evt->user_data;
    if (evt->event_id == HTTP_EVENT_ON_DATA && r) {
        int avail = r->cap - r->len - 1;
        int copy  = evt->data_len < avail ? evt->data_len : avail;
        if (copy > 0) {
            memcpy(r->buf + r->len, evt->data, copy);
            r->len += copy;
            r->buf[r->len] = '\0';
        }
    }
    return ESP_OK;
}

/* POST a JSON string to http://<server>/push */
static void signaling_post(const char *json_str)
{
    char url[128];
    snprintf(url, sizeof(url), "http://%s:%d/push",
             CONFIG_SIGNALING_SERVER_IP, CONFIG_SIGNALING_SERVER_PORT);

    esp_http_client_config_t cfg = {
        .url        = url,
        .method     = HTTP_METHOD_POST,
        .timeout_ms = 5000,
    };
    esp_http_client_handle_t client = esp_http_client_init(&cfg);
    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_post_field(client, json_str, strlen(json_str));

    esp_err_t err = esp_http_client_perform(client);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "POST /push failed: %s", esp_err_to_name(err));
    } else {
        ESP_LOGI(TAG, "POST /push -> %d",
                 esp_http_client_get_status_code(client));
    }
    esp_http_client_cleanup(client);
}

/* Signaling TX task: dequeue messages and POST to Python */
static void signaling_tx_task(void *arg)
{
    sig_msg_t *msg;
    while (running) {
        if (xQueueReceive(sig_tx_queue, &msg, pdMS_TO_TICKS(500)) == pdTRUE) {
            cJSON *root = cJSON_CreateObject();
            if (msg->type == ESP_PEER_MSG_TYPE_SDP) {
                cJSON_AddStringToObject(root, "type", "offer");
                cJSON_AddStringToObject(root, "sdp",  msg->data);
                ESP_LOGI(TAG, "=== ESP32 SDP OFFER ===");
                ESP_LOGI(TAG, "%s", msg->data);
                ESP_LOGI(TAG, "=== END OFFER ===");
            } else if (msg->type == ESP_PEER_MSG_TYPE_CANDIDATE) {
                cJSON_AddStringToObject(root, "type",      "candidate");
                cJSON_AddStringToObject(root, "candidate", msg->data);
                cJSON_AddStringToObject(root, "sdpMid",    "0");
                cJSON_AddNumberToObject(root, "sdpMLineIndex", 0);
            }
            char *json = cJSON_PrintUnformatted(root);
            if (json) {
                ESP_LOGI(TAG, "Signaling TX [%s]: %d bytes",
                         msg->type == ESP_PEER_MSG_TYPE_SDP ? "SDP" : "ICE",
                         (int)strlen(json));
                signaling_post(json);
                cJSON_free(json);
            }
            cJSON_Delete(root);
            free(msg->data);
            free(msg);
        }
    }
    vTaskDelete(NULL);
}

/* Signaling RX task: poll GET /pull for answer/ICE from Python */
static void signaling_rx_task(void *arg)
{
    char url[128];
    snprintf(url, sizeof(url), "http://%s:%d/pull",
             CONFIG_SIGNALING_SERVER_IP, CONFIG_SIGNALING_SERVER_PORT);

    char resp_buf[4096];

    while (running) {
        http_resp_t resp = { .buf = resp_buf, .len = 0, .cap = sizeof(resp_buf) };
        esp_http_client_config_t cfg = {
            .url           = url,
            .method        = HTTP_METHOD_GET,
            .timeout_ms    = 10000,
            .event_handler = http_evt_handler,
            .user_data     = &resp,
        };
        esp_http_client_handle_t client = esp_http_client_init(&cfg);
        esp_err_t err = esp_http_client_perform(client);
        int status = esp_http_client_get_status_code(client);
        esp_http_client_cleanup(client);

        if (err != ESP_OK || status != 200 || resp.len == 0) {
            vTaskDelay(pdMS_TO_TICKS(200));
            continue;
        }

        ESP_LOGI(TAG, "GET /pull -> %d bytes", resp.len);

        cJSON *root = cJSON_Parse(resp_buf);
        if (!root) {
            ESP_LOGW(TAG, "Failed to parse signaling JSON");
            continue;
        }

        cJSON *type_obj = cJSON_GetObjectItem(root, "type");
        const char *type_str = cJSON_GetStringValue(type_obj);

        if (type_str && strcmp(type_str, "answer") == 0) {
            cJSON *sdp_obj = cJSON_GetObjectItem(root, "sdp");
            const char *sdp = cJSON_GetStringValue(sdp_obj);
            if (sdp) {
                ESP_LOGI(TAG, "Got SDP answer (%d bytes)", (int)strlen(sdp));
                ESP_LOGI(TAG, "=== PYTHON SDP ANSWER (on ESP32) ===");
                ESP_LOGI(TAG, "%s", sdp);
                ESP_LOGI(TAG, "=== END ANSWER ===");
                esp_peer_msg_t msg = {
                    .type = ESP_PEER_MSG_TYPE_SDP,
                    .data = (uint8_t *)sdp,
                    .size = strlen(sdp),
                };
                esp_peer_send_msg(peer_handle, &msg);
            }
        } else if (type_str && strcmp(type_str, "candidate") == 0) {
            cJSON *cand_obj = cJSON_GetObjectItem(root, "candidate");
            const char *cand = cJSON_GetStringValue(cand_obj);
            if (cand) {
                ESP_LOGI(TAG, "Got ICE candidate");
                esp_peer_msg_t msg = {
                    .type = ESP_PEER_MSG_TYPE_CANDIDATE,
                    .data = (uint8_t *)cand,
                    .size = strlen(cand),
                };
                esp_peer_send_msg(peer_handle, &msg);
            }
        }

        cJSON_Delete(root);
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    vTaskDelete(NULL);
}

/* ────────────────────── esp_peer callbacks ─────────────────────── */

static int on_state_cb(esp_peer_state_t state, void *ctx)
{
    const char *names[] = {
        "CLOSED", "DISCONNECTED", "NEW_CONNECTION", "PAIRING", "PAIRED",
        "CONNECTING", "CONNECTED", "CONNECT_FAILED",
        "DC_CONNECTED", "DC_OPENED", "DC_CLOSED", "DC_DISCONNECTED",
    };
    int idx = (int)state;
    ESP_LOGI(TAG, "Peer state: %s (%d)",
             idx < 12 ? names[idx] : "UNKNOWN", idx);

    if (state == ESP_PEER_STATE_CONNECTED) {
        peer_connected = true;
        ESP_LOGI(TAG, "*** WebRTC CONNECTED — audio flowing ***");
    } else if (state == ESP_PEER_STATE_DISCONNECTED ||
               state == ESP_PEER_STATE_CONNECT_FAILED) {
        peer_connected = false;
    }
    return 0;
}

static int on_msg_cb(esp_peer_msg_t *msg, void *ctx)
{
    /* Queue the message for the signaling TX task (non-blocking) */
    sig_msg_t *m = calloc(1, sizeof(sig_msg_t));
    if (!m) return -1;
    m->type = msg->type;
    m->size = msg->size;
    m->data = strndup((const char *)msg->data, msg->size);
    if (!m->data) { free(m); return -1; }

    if (xQueueSend(sig_tx_queue, &m, pdMS_TO_TICKS(100)) != pdTRUE) {
        ESP_LOGW(TAG, "Signaling TX queue full, dropping message");
        free(m->data);
        free(m);
    }
    return 0;
}

static int on_audio_data_cb(esp_peer_audio_frame_t *frame, void *ctx)
{
    static int rx_count = 0;

    /* Decode G711A -> PCM16 mono, then duplicate to stereo for speaker */
    int16_t stereo[FRAME_SAMPLES * 2];
    int samples = frame->size;
    if (samples > FRAME_SAMPLES) samples = FRAME_SAMPLES;

    /* Log first frame and then every 250 frames (~5s) */
    if (rx_count == 0) {
        ESP_LOGI(TAG, "*** First audio frame from Python: %d bytes (G711A), "
                 "first 4 bytes: %02x %02x %02x %02x",
                 frame->size,
                 frame->size > 0 ? frame->data[0] : 0,
                 frame->size > 1 ? frame->data[1] : 0,
                 frame->size > 2 ? frame->data[2] : 0,
                 frame->size > 3 ? frame->data[3] : 0);
    }
    rx_count++;
    if (rx_count % 250 == 0) {
        ESP_LOGI(TAG, "Audio RX: received %d frames from Python, last=%d bytes",
                 rx_count, frame->size);
    }

    for (int i = 0; i < samples; i++) {
        int16_t s = alaw_to_pcm16(frame->data[i]);
        stereo[i * 2]     = s;   /* left  */
        stereo[i * 2 + 1] = s;   /* right */
    }

    int ret = esp_codec_dev_write(spk_dev, stereo, samples * 4);
    if (rx_count <= 3 || rx_count % 250 == 0) {
        /* Log PCM stats for debugging */
        int16_t max_val = 0;
        for (int i = 0; i < samples; i++) {
            int16_t v = stereo[i * 2];
            if (v < 0) v = -v;
            if (v > max_val) max_val = v;
        }
        ESP_LOGI(TAG, "Speaker write: %d samples, ret=%d, peak=%d",
                 samples, ret, max_val);
    }

    return 0;
}

/* ─────────────────── Audio capture task (mic) ─────────────────── */

static void audio_capture_task(void *arg)
{
    uint8_t stereo_buf[STEREO_PCM_BYTES];
    int16_t *stereo = (int16_t *)stereo_buf;
    uint8_t  g711a[G711A_FRAME_BYTES];
    uint32_t pts = 0;

    ESP_LOGI(TAG, "Audio capture started (%d ms frames)", FRAME_MS);

    while (running) {
        /* Read stereo PCM from mic (blocks ~20ms) */
        int ret = esp_codec_dev_read(mic_dev, stereo_buf, STEREO_PCM_BYTES);
        if (ret < 0) {
            vTaskDelay(pdMS_TO_TICKS(FRAME_MS));
            continue;
        }

        if (!peer_connected) continue;

        /* Extract left channel and encode to G711A */
        for (int i = 0; i < FRAME_SAMPLES; i++) {
            g711a[i] = pcm16_to_alaw(stereo[i * 2]);
        }

        /* Send to remote peer */
        esp_peer_audio_frame_t frame = {
            .data = g711a,
            .size = G711A_FRAME_BYTES,
            .pts  = pts,
        };
        esp_peer_send_audio(peer_handle, &frame);
        pts += FRAME_SAMPLES;
    }
    vTaskDelete(NULL);
}

/* ────────────────── WebRTC main loop task ─────────────────────── */

static void webrtc_loop_task(void *arg)
{
    ESP_LOGI(TAG, "WebRTC main loop started");
    while (running) {
        esp_peer_main_loop(peer_handle);
        vTaskDelay(pdMS_TO_TICKS(20));
    }
    vTaskDelete(NULL);
}

/* ─────────────────────────── app_main ──────────────────────────── */

void app_main(void)
{
    /* NVS (required by WiFi) */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }

    /* WiFi */
    wifi_init();
    ESP_LOGI(TAG, "Waiting for WiFi...");
    xEventGroupWaitBits(wifi_events, WIFI_CONNECTED_BIT,
                        pdFALSE, pdTRUE, portMAX_DELAY);

    /* Audio hardware */
    audio_init();

    /* Signaling queue */
    sig_tx_queue = xQueueCreate(10, sizeof(sig_msg_t *));

    /* esp_peer WebRTC setup */
    esp_peer_default_cfg_t extra = {
        .agent_recv_timeout = 500,
    };

    esp_peer_cfg_t cfg = {
        .role      = ESP_PEER_ROLE_CONTROLLING,
        .audio_dir = ESP_PEER_MEDIA_DIR_SEND_RECV,
        .audio_info = {
            .codec       = ESP_PEER_AUDIO_CODEC_G711A,
            .sample_rate = SAMPLE_RATE,
            .channel     = 1,
        },
        .on_state      = on_state_cb,
        .on_msg        = on_msg_cb,
        .on_audio_data = on_audio_data_cb,
        .extra_cfg     = &extra,
        .extra_size    = sizeof(extra),
    };

    int err2 = esp_peer_open(&cfg, esp_peer_get_default_impl(), &peer_handle);
    if (err2 != ESP_PEER_ERR_NONE) {
        ESP_LOGE(TAG, "esp_peer_open failed: %d", err2);
        return;
    }
    ESP_LOGI(TAG, "esp_peer opened (CONTROLLING, G711A, 8kHz mono)");

    /* Start tasks */
    xTaskCreatePinnedToCore(webrtc_loop_task,  "webrtc",   25 * 1024, NULL, 5, NULL, 1);
    xTaskCreatePinnedToCore(signaling_tx_task, "sig_tx",    8 * 1024, NULL, 4, NULL, 0);
    xTaskCreatePinnedToCore(signaling_rx_task, "sig_rx",    8 * 1024, NULL, 4, NULL, 0);
    xTaskCreatePinnedToCore(audio_capture_task,"mic_cap",   4 * 1024, NULL, 6, NULL, 0);

    /* Kick off: generate SDP offer -> on_msg_cb -> signaling TX */
    ESP_LOGI(TAG, "Creating new WebRTC connection (generating offer)...");
    esp_peer_new_connection(peer_handle);

    ESP_LOGI(TAG, "Setup complete. Waiting for Python peer to connect...");
}
