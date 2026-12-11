
#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>

// ---------- HARDWARE PINS ----------
#define DHTPIN 26
#define DHTTYPE DHT11

#define IR_PIN 27

#define CLK_PIN 32
#define DT_PIN 33
#define SW_PIN 25

DHT dht(DHTPIN, DHTTYPE);

// ---------- WIFI ----------
const char* ssid = "Hitesh";
const char* password = "12345678";

// ---------- MQTT ----------
const char* mqtt_server = "172.20.10.2";
const int mqtt_port = 1883;
const char* mqtt_topic = "edgeai/sensors/reading";

WiFiClient espClient;
PubSubClient mqttClient(espClient);

// ---------- TIMING ----------
unsigned long lastPublishTime = 0;
const unsigned long publishInterval = 500;

unsigned long lastDHTReadTime = 0;
const unsigned long dhtInterval = 2000;

// Digital input sampling and debounce
const unsigned long sampleInterval = 5;
const unsigned long irDebounceTime = 20;
const unsigned long buttonDebounceTime = 35;

unsigned long lastSampleTime = 0;

// ---------- ENCODER ----------
int lastCLK;
long rotationCount = 0;

// ---------- DHT DATA ----------
float temperature = NAN;
float humidity = NAN;
bool dhtDataAvailable = false;

// ---------- IR EVENT TRACKING ----------
int irCandidateState = 0;
int irStableState = 0;

unsigned long irCandidateSince = 0;
unsigned long irEventCount = 0;

// ---------- BUTTON EVENT TRACKING ----------
int buttonCandidateState = 0;
int buttonStableState = 0;

unsigned long buttonCandidateSince = 0;
unsigned long buttonPressCount = 0;

// ---------- WIFI CONNECTION ----------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to Wi-Fi...");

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

    String clientId = "ESP32-EdgeAI-";
    clientId += String((uint32_t)ESP.getEfuseMac(), HEX);

    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("Connected!");
    } else {
      Serial.print("Failed, state = ");
      Serial.println(mqttClient.state());
      delay(3000);
    }
  }
}

// ---------- ENCODER READING ----------
void readEncoder() {
  int currentCLK = digitalRead(CLK_PIN);

  if (currentCLK != lastCLK && currentCLK == LOW) {
    if (digitalRead(DT_PIN) != currentCLK) {
      rotationCount++;
    } else {
      rotationCount--;
    }
  }

  lastCLK = currentCLK;
}

// ---------- FAST IR AND BUTTON SAMPLING ----------
void readDigitalInputs() {

  unsigned long now = millis();

  // IR: LOW = object detected
  int rawIR = (digitalRead(IR_PIN) == LOW) ? 1 : 0;

  if (rawIR != irCandidateState) {
    irCandidateState = rawIR;
    irCandidateSince = now;
  }

  if (irCandidateState != irStableState &&
      now - irCandidateSince >= irDebounceTime) {

    irStableState = irCandidateState;

    // Count each new object detection
    if (irStableState == 1) {
      irEventCount++;
      Serial.println("IR EVENT: Object detected!");
    }
  }

  // Button: LOW = pressed
  int rawButton = (digitalRead(SW_PIN) == LOW) ? 1 : 0;

  if (rawButton != buttonCandidateState) {
    buttonCandidateState = rawButton;
    buttonCandidateSince = now;
  }

  if (buttonCandidateState != buttonStableState &&
      now - buttonCandidateSince >= buttonDebounceTime) {

    buttonStableState = buttonCandidateState;

    // Count each new button press
    if (buttonStableState == 1) {
      buttonPressCount++;
      Serial.println("BUTTON EVENT: Button pressed!");
    }
  }
}

// ---------- DHT11 READING ----------
void readDHT() {

  unsigned long now = millis();

  if (now - lastDHTReadTime >= dhtInterval) {

    lastDHTReadTime = now;

    float newTemperature = dht.readTemperature();
    float newHumidity = dht.readHumidity();

    if (!isnan(newTemperature) && !isnan(newHumidity)) {
      temperature = newTemperature;
      humidity = newHumidity;
      dhtDataAvailable = true;
    } else {
      Serial.println("DHT11 reading failed!");
    }
  }
}

// ---------- SETUP ----------
void setup() {

  Serial.begin(115200);

  dht.begin();

  pinMode(IR_PIN, INPUT);

  pinMode(CLK_PIN, INPUT_PULLUP);
  pinMode(DT_PIN, INPUT_PULLUP);
  pinMode(SW_PIN, INPUT_PULLUP);

  // Initialize encoder
  lastCLK = digitalRead(CLK_PIN);

  // Initialize IR state
  irStableState = (digitalRead(IR_PIN) == LOW) ? 1 : 0;
  irCandidateState = irStableState;

  // Initialize button state
  buttonStableState = (digitalRead(SW_PIN) == LOW) ? 1 : 0;
  buttonCandidateState = buttonStableState;

  unsigned long now = millis();

  irCandidateSince = now;
  buttonCandidateSince = now;

  // Allow the first DHT reading immediately
  lastDHTReadTime = now - dhtInterval;

  Serial.println("\nESP32 Edge AI Sensor System Starting...");

  mqttClient.setServer(mqtt_server, mqtt_port);

  connectWiFi();
}

// ---------- MAIN LOOP ----------
void loop() {

  unsigned long currentTime = millis();

  // Maintain Wi-Fi
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  // Maintain MQTT
  if (WiFi.status() == WL_CONNECTED) {

    if (!mqttClient.connected()) {
      connectMQTT();
    }

    mqttClient.loop();
  }

  // Sample digital inputs frequently
  if (currentTime - lastSampleTime >= sampleInterval) {

    lastSampleTime = currentTime;

    readDigitalInputs();
    readEncoder();
  }

  // Read DHT11 separately
  readDHT();

  // Publish every 500 milliseconds
  currentTime = millis();

  if (currentTime - lastPublishTime >= publishInterval) {

    lastPublishTime = currentTime;

    if (!mqttClient.connected()) {
      Serial.println("MQTT disconnected. Data not published.");
      return;
    }

    if (!dhtDataAvailable) {
      Serial.println("Waiting for valid DHT11 reading...");
      return;
    }

    // JSON payload
    char payload[350];

    snprintf(payload, sizeof(payload),
      "{\"device_id\":\"esp32_edge_ai\","
      "\"temperature\":%.1f,"
      "\"humidity\":%.1f,"
      "\"object_detected\":%d,"
      "\"ir_event_count\":%lu,"
      "\"rotation_count\":%ld,"
      "\"button_pressed\":%d,"
      "\"button_press_count\":%lu}",
      temperature,
      humidity,
      irStableState,
      irEventCount,
      rotationCount,
      buttonStableState,
      buttonPressCount
    );

    Serial.println("\nPublishing sensor data:");
    Serial.println(payload);

    if (mqttClient.publish(mqtt_topic, payload)) {
      Serial.println("MQTT publish successful!");
    } else {
      Serial.println("MQTT publish failed!");
    }
  }

  delay(1);
}
