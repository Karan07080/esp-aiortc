# ESP32 WebRTC ↔ Python (aiortc) — Complete Project Guide

## 📌 Project Purpose

You are building a **peer-to-peer real-time communication link** between:

- **ESP32 microcontroller** (using Espressif's `esp_peer` component from `esp-webrtc-solution`)
- **Python application on a PC/server** (using `aiortc`)

The goal is to stream **audio, video, or data** directly between the ESP32 and a Python process using the **WebRTC protocol** — the same standard used by video call apps like Google Meet or WhatsApp.

### Use Cases
- Stream live camera feed from ESP32-S3 to a Python app for AI/CV processing
- Send commands or sensor data over a real-time data channel
- Build a low-latency IoT communication pipeline without a broker
- Remote monitoring with audio/video from an embedded device

---

## 🧠 How WebRTC Works (Quick Overview)

WebRTC has three layers you need to understand:

```
┌──────────────────────────────────────────────────────┐
│  Layer 1: Signaling  (YOU build this)                │
│  → Exchange SDP offer/answer + ICE candidates        │
│  → Over HTTP, WebSocket, MQTT, or raw TCP            │
├──────────────────────────────────────────────────────┤
│  Layer 2: ICE / NAT Traversal  (built-in)            │
│  → Finds the best network path between peers         │
│  → Uses STUN (and optionally TURN) servers           │
├──────────────────────────────────────────────────────┤
│  Layer 3: Media / Data Transport  (built-in)         │
│  → DTLS-SRTP for encrypted audio/video               │
│  → SCTP for data channels                            │
└──────────────────────────────────────────────────────┘
```

**Layers 2 and 3 are handled automatically** by both `esp_peer` and `aiortc`. You only need to wire up **Layer 1 — Signaling**.

---

## 🏗️ Architecture

```
┌─────────────────────┐        Signaling         ┌─────────────────────┐
│     ESP32           │  ←── SDP + ICE ──→        │   Python PC/Server  │
│                     │  (HTTP/WS/MQTT/TCP)        │                     │
│   esp_peer          │                            │   aiortc            │
│   ├─ ICE agent      │  ←── RTP/RTCP  ──→        │   ├─ ICE agent      │
│   ├─ DTLS-SRTP      │  (direct P2P UDP)          │   ├─ DTLS-SRTP      │
│   ├─ H.264 encoder  │                            │   ├─ H.264 decoder  │
│   └─ OPUS encoder   │                            │   └─ OPUS decoder   │
└─────────────────────┘                            └─────────────────────┘
```

---

## 📦 What You Need

### ESP32 Side

#### Hardware
- ESP32-S3 (recommended — has hardware H.264 encoder support)
- Camera module (e.g., OV2640 or similar) if streaming video
- Microphone if streaming audio
- Wi-Fi connection

#### Software / Firmware
- **ESP-IDF** (v5.1 or later recommended)
- **esp-webrtc-solution** repo cloned
- Required component: `components/esp_peer`
- Supporting components: `esp_capture`, `esp_codec_dev` (for audio/video I/O)

#### ESP-IDF Configuration (`sdkconfig`)
```ini
# DTLS (required for WebRTC encryption)
CONFIG_MBEDTLS_SSL_PROTO_DTLS=y
CONFIG_MBEDTLS_SSL_DTLS_SRTP=y

# Increase stack and heap for WebRTC
CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192
CONFIG_SPIRAM_USE_MALLOC=y  # if using PSRAM

# Network
CONFIG_ESP_WIFI_ENABLE_WPA3_SAE=y
```

#### CMakeLists.txt
```cmake
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)

set(EXTRA_COMPONENT_DIRS
    "/path/to/esp-webrtc-solution/components"
)

project(my_webrtc_project)
```

---

### Python Side

#### Requirements
```bash
pip install aiortc aiohttp aiohttp-cors
pip install opencv-python  # if you want to display/process video
pip install numpy
```

#### Python Version
- Python 3.8 or later

---

## 🔧 Step-by-Step Implementation

### Step 1 — Choose Your Signaling Transport

Pick ONE of these options:

| Option | Best For | Complexity |
|--------|----------|------------|
| HTTP (offer/answer polling) | LAN, quick prototype | Low |
| WebSocket | LAN or internet, bidirectional | Medium |
| MQTT | IoT, cloud-connected ESP32 | Medium |
| Raw TCP socket | Direct wired/LAN only | Low |

For getting started, **HTTP** is the easiest. The `esp-webrtc-solution` repo even includes an HTTP signaling example.

---

### Step 2 — ESP32 Firmware Code

#### `main.c` — Core WebRTC Setup
```c
#include "esp_peer.h"
#include "esp_peer_default.h"

static esp_peer_handle_t peer = NULL;

// Callback: received a message (SDP or ICE candidate) from remote
static int on_peer_msg(esp_peer_msg_t *msg, void *ctx) {
    if (msg->type == ESP_PEER_MSG_SDP) {
        // Got remote SDP — send your answer back via signaling
        send_sdp_via_signaling((char *)msg->data, msg->size);
    }
    return 0;
}

// Callback: ICE connection state changed
static int on_peer_connected(void *ctx) {
    printf("WebRTC peer connected!\n");
    return 0;
}

// Callback: received video frame from remote (if applicable)
static int on_video_data(esp_peer_video_frame_t *frame, void *ctx) {
    // Process incoming video frame
    return 0;
}

void webrtc_task(void *arg) {
    esp_peer_cfg_t cfg = {
        .uid           = "esp32-peer",
        .stun_urls     = "stun:stun.l.google.com:19302",
        .on_msg        = on_peer_msg,
        .on_connected  = on_peer_connected,
        .on_video_data = on_video_data,
        .ctx           = NULL,
    };

    esp_peer_open(&cfg, &peer);

    // Start as offerer (ESP32 creates the offer)
    esp_peer_new_connection(peer, ESP_PEER_ROLE_OFFERER);

    // Main loop — must run continuously
    while (1) {
        esp_peer_main_loop(peer);
        vTaskDelay(pdMS_TO_TICKS(10));
    }
}

void app_main(void) {
    // Initialize NVS, WiFi, etc. first...
    wifi_init();
    signaling_server_init();  // your HTTP or WebSocket signaling
    
    xTaskCreate(webrtc_task, "webrtc", 8192, NULL, 5, NULL);
}
```

#### Signaling via HTTP (ESP32 as HTTP client)
```c
// Send your SDP offer to Python server
void send_sdp_via_signaling(const char *sdp, int len) {
    esp_http_client_config_t config = {
        .url = "http://192.168.1.100:8080/offer",  // Python server IP
        .method = HTTP_METHOD_POST,
    };
    esp_http_client_handle_t client = esp_http_client_init(&config);
    esp_http_client_set_post_field(client, sdp, len);
    esp_http_client_perform(client);
    esp_http_client_cleanup(client);
}

// Poll for SDP answer from Python server
void poll_for_answer(void) {
    // GET http://192.168.1.100:8080/answer
    // When received, feed it to esp_peer:
    esp_peer_msg_t msg = {
        .type = ESP_PEER_MSG_SDP,
        .data = (uint8_t *)answer_sdp,
        .size = strlen(answer_sdp),
    };
    esp_peer_send_msg(peer, &msg);
}
```

---

### Step 3 — Python (aiortc) Code

#### `server.py` — Signaling Server + WebRTC Peer
```python
import asyncio
import json
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaPlayer
from aiortc.contrib.media import MediaRecorder

pcs = set()
pending_offer = None
pending_answer = None

async def handle_offer(request):
    """ESP32 sends its SDP offer here"""
    global pending_answer
    
    body = await request.text()
    offer = RTCSessionDescription(sdp=body, type="offer")
    
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("track")
    def on_track(track):
        print(f"Receiving {track.kind} track from ESP32")
        if track.kind == "video":
            # Save or process video
            recorder = MediaRecorder("output.mp4")
            recorder.addTrack(track)
            asyncio.ensure_future(recorder.start())
        elif track.kind == "audio":
            pass  # handle audio

    @pc.on("datachannel")
    def on_datachannel(channel):
        @channel.on("message")
        def on_message(message):
            print(f"Data from ESP32: {message}")
            channel.send("ACK from Python")

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        print(f"Connection state: {pc.connectionState}")
        if pc.connectionState == "failed":
            await pc.close()
            pcs.discard(pc)

    # Process offer and create answer
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    # Wait for ICE gathering
    await asyncio.sleep(1)

    pending_answer = pc.localDescription.sdp
    return web.Response(text="OK")


async def handle_get_answer(request):
    """ESP32 polls this endpoint to get the SDP answer"""
    global pending_answer
    if pending_answer:
        sdp = pending_answer
        pending_answer = None
        return web.Response(text=sdp)
    return web.Response(status=204)  # No content yet


async def on_shutdown(app):
    coros = [pc.close() for pc in pcs]
    await asyncio.gather(*coros)
    pcs.clear()


if __name__ == "__main__":
    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_post("/offer", handle_offer)
    app.router.add_get("/answer", handle_get_answer)
    
    print("Signaling server running on http://0.0.0.0:8080")
    web.run_app(app, host="0.0.0.0", port=8080)
```

---

### Step 4 — Connection Flow

```
ESP32                              Python Server
  │                                     │
  │── WiFi connects ──────────────────► │
  │                                     │
  │── createOffer() ──────────────────► │
  │   POST /offer {sdp: "v=0..."}       │
  │                                     │── setRemoteDescription(offer)
  │                                     │── createAnswer()
  │                                     │── setLocalDescription(answer)
  │                                     │
  │◄─ GET /answer {sdp: "v=0..."} ───── │
  │── setRemoteDescription(answer)      │
  │                                     │
  │◄══ ICE candidate exchange ════════► │  (happens automatically)
  │                                     │
  │◄══ DTLS handshake ════════════════► │  (happens automatically)
  │                                     │
  │◄══ RTP/RTCP media stream ═════════► │  ← You're live! 🎉
```

---

## 🎥 Codec Configuration

### Recommended Combination
Use **H.264 + OPUS** — supported natively by both sides.

| Media | ESP32 Codec | Python (aiortc) |
|-------|------------|-----------------|
| Video | H.264 (hardware on S3) | H.264 ✅ |
| Video | MJPEG | VP8 ❌ (mismatch) |
| Audio | OPUS | OPUS ✅ |
| Audio | G.711 (PCMU/PCMA) | G.711 ✅ |
| Data  | SCTP data channel | RTCDataChannel ✅ |

### esp_peer Video Config
```c
esp_peer_video_cfg_t video_cfg = {
    .codec    = ESP_PEER_VIDEO_CODEC_H264,
    .width    = 640,
    .height   = 480,
    .fps      = 15,
    .bitrate  = 500000,  // 500 kbps
};
```

---

## 🌐 Networking Scenarios

### Same LAN (Simplest)
- No STUN/TURN needed
- ESP32 and Python PC on same Wi-Fi router
- Use local IP addresses directly

### Through the Internet
```python
# Add STUN server in aiortc
from aiortc import RTCConfiguration, RTCIceServer

pc = RTCPeerConnection(configuration=RTCConfiguration(
    iceServers=[
        RTCIceServer(urls="stun:stun.l.google.com:19302"),
        # Add TURN server if behind strict NAT:
        # RTCIceServer(urls="turn:your.turn.server", username="user", credential="pass")
    ]
))
```

```c
// Add STUN server in esp_peer config
esp_peer_cfg_t cfg = {
    .stun_urls = "stun:stun.l.google.com:19302",
    // .turn_urls = "turn:your.turn.server",
    // .turn_username = "user",
    // .turn_password = "pass",
};
```

---

## 📁 Suggested Project Structure

```
my_webrtc_project/
│
├── esp32_firmware/                  ← ESP-IDF project
│   ├── main/
│   │   ├── CMakeLists.txt
│   │   ├── main.c                   ← app_main, webrtc setup
│   │   ├── signaling.c              ← HTTP/WS signaling client
│   │   └── camera.c                 ← camera capture + encoding
│   ├── components/                  ← symlink or copy esp-webrtc-solution/components
│   ├── CMakeLists.txt
│   └── sdkconfig
│
├── python_server/                   ← Python aiortc side
│   ├── server.py                    ← signaling HTTP server + WebRTC peer
│   ├── requirements.txt
│   └── output/                      ← saved recordings
│
└── README.md
```

---

## ✅ Quick Checklist

### Before You Start
- [ ] ESP-IDF installed and working (`idf.py --version`)
- [ ] `esp-webrtc-solution` repo cloned
- [ ] Python 3.8+ with `aiortc` installed
- [ ] ESP32 and PC on same Wi-Fi network (for local testing)
- [ ] Know your Python server's local IP (e.g. `192.168.1.100`)

### ESP32 Firmware
- [ ] `CONFIG_MBEDTLS_SSL_PROTO_DTLS=y` in sdkconfig
- [ ] `CONFIG_MBEDTLS_SSL_DTLS_SRTP=y` in sdkconfig
- [ ] `esp_peer` component included in build
- [ ] Signaling transport implemented (HTTP client or WS)
- [ ] Camera/microphone initialized before calling `esp_peer_open()`
- [ ] `esp_peer_main_loop()` running in a dedicated FreeRTOS task

### Python Server
- [ ] Signaling server running and accessible from ESP32
- [ ] `RTCPeerConnection` created per connection
- [ ] SDP answer sent back to ESP32
- [ ] Track/datachannel handlers registered
- [ ] STUN config added if testing across internet

---

## 🐛 Common Issues & Fixes

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| DTLS handshake fails | mbedTLS DTLS-SRTP not enabled | Enable in sdkconfig |
| No video received | Codec mismatch | Ensure both use H.264 |
| ICE fails on internet | NAT blocking UDP | Add STUN, then TURN server |
| ESP32 crashes in WebRTC task | Stack too small | Increase task stack to 16384 |
| Python shows no tracks | SDP offer not processed before answer | Check signaling timing |
| Audio crackle/dropouts | OPUS frame size mismatch | Match frame duration (20ms typical) |

---

## 📚 Key References

| Resource | Link |
|----------|------|
| esp-webrtc-solution repo | https://github.com/espressif/esp-webrtc-solution |
| esp_peer component | `components/esp_peer/` in above repo |
| aiortc documentation | https://aiortc.readthedocs.io |
| aiortc examples | https://github.com/aiortc/aiortc/tree/main/examples |
| ESP-IDF docs | https://docs.espressif.com/projects/esp-idf |
| WebRTC standard (MDN) | https://developer.mozilla.org/en-US/docs/Web/API/WebRTC_API |
| Free STUN server | `stun:stun.l.google.com:19302` |

---

*Document prepared for ESP32 (esp_peer) ↔ Python (aiortc) WebRTC integration project.*
