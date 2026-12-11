
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>

// ---------- HARDWARE ----------
#define DHTPIN 4
#define DHTTYPE DHT11

DHT dht(DHTPIN, DHTTYPE);

// ---------- WI-FI DETAILS ----------
// Enter the same hotspot credentials used by Raspberry Pi.
const char* ssid = "Hitesh";
const char* password = "12345678";

// ---------- MQTT DETAILS ----------
const char* mqtt_server = "172.20.10.2";
const int mqtt_port = 1883;
const char* mqtt_topic = "edgeai/sensors/reading";

WiFiClient espClient;
PubSubClient mqttClient(espClient);

// ---------- TIMING ----------
unsigned long lastPublishTime = 0;
const unsigned long publishInterval = 5000;

// ---------- WI-FI CONNECTION ----------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to Wi-Fi");

  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);

  int attempts = 0;

  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWi-Fi connected!");
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\nWi-Fi connection failed.");
  }
}

// ---------- MQTT CONNECTION ----------
void connectMQTT() {
  if (mqttClient.connected()) return;

  while (WiFi.status() == WL_CONNECTED &&
         !mqttClient.connected()) {

    Serial.print("Connecting to MQTT...");

    String clientId = "ESP32-DHT11-";
    clientId += String((uint32_t)ESP.getEfuseMac(), HEX);

    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("connected!");
    } else {
      Serial.print("failed, state = ");
      Serial.println(mqttClient.state());
      Serial.println("Retrying in 3 seconds...");
      delay(3000);
    }
  }
}

// ---------- SETUP ----------
void setup() {
  Serial.begin(115200);

  dht.begin();

  Serial.println("\nESP32 DHT11 MQTT Starting...");

  mqttClient.setServer(mqtt_server, mqtt_port);

  connectWiFi();
}

// ---------- MAIN LOOP ----------
void loop() {

  // Maintain Wi-Fi connection
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  // Maintain MQTT connection
  if (WiFi.status() == WL_CONNECTED) {
    if (!mqttClient.connected()) {
      connectMQTT();
    }

    mqttClient.loop();
  }

  // Publish sensor readings every 5 seconds
  unsigned long currentTime = millis();

  if (currentTime - lastPublishTime >= publishInterval) {
    lastPublishTime = currentTime;

    if (!mqttClient.connected()) {
      Serial.println("MQTT disconnected. Reading not published.");
      return;
    }

    float temperature = dht.readTemperature();
    float humidity = dht.readHumidity();

    if (isnan(temperature) || isnan(humidity)) {
      Serial.println("DHT11 reading failed!");
      return;
    }

    // JSON payload compatible with Raspberry Pi receiver
    char payload[180];

    snprintf(payload, sizeof(payload),
      "{\"device_id\":\"esp32_dht11\","
      "\"temperature\":%.1f,"
      "\"humidity\":%.1f}",
      temperature, humidity
    );

    Serial.print("Publishing: ");
    Serial.println(payload);

    if (mqttClient.publish(mqtt_topic, payload)) {
      Serial.println("MQTT publish successful!");
    } else {
      Serial.println("MQTT publish failed!");
    }
  }

  delay(10);
}
