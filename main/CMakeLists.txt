idf_component_register(SRCS "esp-aiortc.c"
                    INCLUDE_DIRS "."
                    PRIV_REQUIRES nvs_flash esp_wifi esp_event esp_netif
                                  esp_http_client json driver)
