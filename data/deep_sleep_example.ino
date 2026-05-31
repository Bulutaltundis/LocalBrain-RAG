// ESP32 Deep Sleep örneği - 30 saniyede bir uyanır
#define uS_TO_S_FACTOR 1000000ULL
#define TIME_TO_SLEEP  30

RTC_DATA_ATTR int bootCount = 0;  // RTC belleğinde saklanır, uykuda silinmez

void setup() {
  Serial.begin(115200);
  delay(1000);
  ++bootCount;
  Serial.println("Boot sayisi: " + String(bootCount));

  // Güç tasarrufu: gereksiz radyoları kapat
  WiFi.mode(WIFI_OFF);
  btStop();

  // Timer ile uyandırmayı ayarla
  esp_sleep_enable_timer_wakeup(TIME_TO_SLEEP * uS_TO_S_FACTOR);
  Serial.println("Uykuya geciliyor...");
  Serial.flush();
  esp_deep_sleep_start();   // buradan sonrası çalışmaz, çip resetlenir
}

void loop() {
  // Deep sleep kullanıldığı için loop hiç çalışmaz
}
