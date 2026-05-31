# ESP32 Güç Tasarrufu Notları

ESP32 projelerinde pil ömrünü uzatmak için kullandığım yöntemler:

## 1. Deep Sleep
En etkili yöntem. `esp_deep_sleep_start()` ile çip neredeyse tamamen kapanır,
sadece RTC çalışır. Akım ~10µA seviyesine iner. Timer veya GPIO ile uyandırılır.

## 2. Light Sleep
CPU duraklatılır ama RAM korunur. `esp_light_sleep_start()`. Wi-Fi modem sleep
ile birlikte kullanılır. Uyanma süresi deep sleep'ten hızlıdır.

## 3. CPU Frekansını Düşürmek
`setCpuFrequencyMhz(80)` ile 240MHz yerine 80MHz kullanmak ölçülebilir tasarruf
sağlar. Hesaplama yoğun olmayan görevlerde idealdir.

## 4. Wi-Fi/BT Kapatma
Kullanılmadığında `WiFi.mode(WIFI_OFF)` ve `btStop()` çağrılır. Radyo en çok
akım tüketen bileşendir.

## 5. ULP Coprocessor
Ultra Low Power işlemci, ana CPU uyurken sensör okuyabilir. Eşik aşılınca ana
çekirdeği uyandırır.
