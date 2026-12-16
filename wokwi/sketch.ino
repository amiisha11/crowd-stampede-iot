/*
 * Intelligent Crowd Density & Stampede Prediction System
 * Layer 1: ESP32 Edge Sensing + Sensor Fusion + MQTT Telemetry + Local Alert
 *
 * Designed for Wokwi Simulator AND directly portable to physical ESP32 hardware.
 *
 * Pinout Summary (Safe for ESP32 with Wi-Fi enabled):
 *   I2C Bus (Shared): SDA = GPIO 21, SCL = GPIO 22  -> SSD1306 (0x3C) & MPU6050 (0x68)
 *   DHT22:            GPIO 4
 *   HC-SR04 Entry:    TRIG = GPIO 18, ECHO = GPIO 19
 *   HC-SR04 Exit:     TRIG = GPIO 16, ECHO = GPIO 17
 *   PIR Motion:       GPIO 27
 *   Pot 1 (Drone):    GPIO 34 (ADC1_CH6 - works with Wi-Fi!)
 *   Pot 2 (Noise):    GPIO 35 (ADC1_CH7 - works with Wi-Fi!)
 *   LEDs (G/Y/R):     GPIO 25, GPIO 26, GPIO 33
 *   Buzzer:           GPIO 32
 */

#include <WiFi.h>
#include <Wire.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ======================= CONFIGURATION =======================
const char* WIFI_SSID     = "Wokwi-GUEST";
const char* WIFI_PASSWORD = "";

// Public MQTT broker for simulation (change to local Mosquitto IP if desired)
const char* MQTT_BROKER   = "broker.hivemq.com";
const int   MQTT_PORT     = 1883;
// IMPORTANT: Customize "student01" to your own unique ID so topics don't collide!
const char* TOPIC_TELEMETRY = "crowd_stampede/amiisha11/zone1/telemetry";
const char* TOPIC_ML_ALERT  = "crowd_stampede/amiisha11/zone1/ml_alert";

// Sampling & gate thresholds
const unsigned long SAMPLE_INTERVAL_MS = 1000; // 1 Hz telemetry
const float GATE_TRIGGER_CM            = 80.0; // Person crossing threshold (< 80 cm)

// ======================= PIN DEFINITIONS =======================
#define PIN_DHT         4
#define PIN_US_IN_TRIG  18
#define PIN_US_IN_ECHO  19
#define PIN_US_OUT_TRIG 16
#define PIN_US_OUT_ECHO 17
#define PIN_PIR         27
#define PIN_POT_DENSITY 34   // ADC1 (safe during Wi-Fi)
#define PIN_POT_NOISE   35   // ADC1 (safe during Wi-Fi)
#define PIN_LED_GREEN   25
#define PIN_LED_YELLOW  26
#define PIN_LED_RED     33
#define PIN_BUZZER      32

#define DHT_TYPE        DHT22
#define SCREEN_WIDTH    128
#define SCREEN_HEIGHT   64

// ======================= HARDWARE OBJECTS =======================
DHT dht(PIN_DHT, DHT_TYPE);
Adafruit_MPU6050 mpu;
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, -1);
WiFiClient espClient;
PubSubClient mqttClient(espClient);

// ======================= RUNTIME STATE =======================
bool hasMPU = false;
bool hasOLED = false;

unsigned long lastSampleMs = 0;
unsigned long lastMqttRetryMs = 0;

// Gate edge-detection state
bool prevEntryBlocked = false;
bool prevExitBlocked  = false;
int  inflowCount      = 0;
int  outflowCount     = 0;

// Density rate-of-change tracking
float prevAerialDensity = 0.0;

// Remote ML override (populated in Phase 5 via MQTT subscription)
int  remoteMlRisk = -1; // -1 = no remote ML alert yet
unsigned long lastMlMs = 0; // when the last ML prediction arrived
const unsigned long ML_TIMEOUT_MS = 6000; // ignore ML if silent for 6 s (fall back to edge rules)

// ======================= TELEMETRY STRUCT =======================
struct Telemetry {
  unsigned long timestamp_ms;
  float aerial_density;   // people / m^2 (simulated UAV YOLOv8/CSRNet feed)
  float density_rate;     // delta people / m^2 per second
  float entry_dist_cm;    // HC-SR04 entry gate
  float exit_dist_cm;     // HC-SR04 exit gate
  int   net_inflow;       // inflowCount - outflowCount
  int   pir_motion;       // 0 or 1
  float temp_c;           // DHT22 temperature
  float humidity_pct;     // DHT22 humidity
  float heat_index_c;     // Feels-like heat stress (°C)
  float noise_db;         // Simulated panic acoustic level (40–110 dB)
  float vib_g;            // Dynamic acceleration / barrier shock (g)
  int   local_risk;       // 0=Safe, 1=Moderate, 2=High, 3=Critical
};

// ======================= HELPER FUNCTIONS =======================

float readUltrasonicCm(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  // 25 ms timeout (~425 cm max range) prevents blocking the main loop
  unsigned long duration = pulseIn(echoPin, HIGH, 25000);
  if (duration == 0) {
    return 400.0; // No echo / clear path
  }
  // Speed of sound ~0.0343 cm/us; divide by 2 for round trip
  return (duration * 0.0343f) / 2.0f;
}

void updateGateCounters(float entryDist, float exitDist) {
  bool entryBlocked = (entryDist < GATE_TRIGGER_CM);
  bool exitBlocked  = (exitDist < GATE_TRIGGER_CM);

  // Rising-edge detection: count once when a person enters the beam
  if (entryBlocked && !prevEntryBlocked) {
    inflowCount++;
  }
  if (exitBlocked && !prevExitBlocked) {
    outflowCount++;
  }

  prevEntryBlocked = entryBlocked;
  prevExitBlocked  = exitBlocked;
}

float readVibrationG() {
  if (!hasMPU) return 0.0;

  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);

  // Total 3D acceleration vector magnitude (m/s^2)
  float totalAccel = sqrt(
    a.acceleration.x * a.acceleration.x +
    a.acceleration.y * a.acceleration.y +
    a.acceleration.z * a.acceleration.z
  );

  // Subtract Earth's gravity (9.81 m/s^2) to isolate dynamic vibration/shock
  float dynamicMs2 = fabs(totalAccel - 9.81f);
  return dynamicMs2 / 9.81f; // Convert to g-force
}

int evaluateLocalRisk(const Telemetry& t) {
  // Multi-factor threshold rules (Edge Failsafe before ML Layer)
  int score = 0;

  // 1. Aerial crowd density (primary physical driver)
  if (t.aerial_density >= 5.0f)      score += 4;
  else if (t.aerial_density >= 3.5f) score += 2;
  else if (t.aerial_density >= 2.0f) score += 1;

  // 2. Rapid density surge (shockwave buildup)
  if (t.density_rate >= 0.40f)       score += 2;
  else if (t.density_rate >= 0.20f)  score += 1;

  // 3. Acoustic panic level (screaming / distress > 85 dB)
  if (t.noise_db >= 90.0f)           score += 2;
  else if (t.noise_db >= 78.0f)      score += 1;

  // 4. Barrier shock / crowd pushing vibration
  if (t.vib_g >= 0.60f)              score += 2;
  else if (t.vib_g >= 0.25f)         score += 1;

  // 5. Severe heat stress in dense crowd
  if (t.heat_index_c >= 38.0f)       score += 1;

  // Map composite score -> 4 risk classes
  if (score >= 6 || t.aerial_density >= 5.2f) return 3; // CRITICAL (Stampede Risk)
  if (score >= 4)                             return 2; // HIGH
  if (score >= 2)                             return 1; // MODERATE
  return 0;                                             // SAFE
}

const char* riskLabel(int risk) {
  switch (risk) {
    case 0:  return "SAFE";
    case 1:  return "MODERATE";
    case 2:  return "HIGH";
    case 3:  return "CRITICAL";
    default: return "UNKNOWN";
  }
}

void updateActuators(int effectiveRisk) {
  digitalWrite(PIN_LED_GREEN,  effectiveRisk == 0 ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, (effectiveRisk == 1 || effectiveRisk == 2) ? HIGH : LOW);
  digitalWrite(PIN_LED_RED,    effectiveRisk == 3 ? HIGH : LOW);

  if (effectiveRisk == 3) {
    tone(PIN_BUZZER, 2200, 350); // Urgent alarm beep
  } else if (effectiveRisk == 2) {
    tone(PIN_BUZZER, 1100, 120); // Short caution chirp
  } else {
    noTone(PIN_BUZZER);
  }
}

void updateOLED(const Telemetry& t, int effectiveRisk) {
  if (!hasOLED) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);

  display.setCursor(0, 0);
  display.print("CROWD MONITOR Z1");
  display.setCursor(104, 0);
  display.print(mqttClient.connected() ? "NET" : "LOC");

  display.drawLine(0, 10, 127, 10, SSD1306_WHITE);

  display.setCursor(0, 14);
  display.printf("Dens: %.2f p/m2", t.aerial_density);

  display.setCursor(0, 24);
  display.printf("Noise:%.0fdB Vib:%.2fg", t.noise_db, t.vib_g);

  display.setCursor(0, 34);
  display.printf("T:%.1fC H:%.0f%% Flow:%d", t.temp_c, t.humidity_pct, t.net_inflow);

  display.drawLine(0, 45, 127, 45, SSD1306_WHITE);

  display.setCursor(0, 50);
  display.setTextSize(1);
  display.printf("RISK: %s", riskLabel(effectiveRisk));
  if (remoteMlRisk >= 0) {
    display.printf(" [ML]");
  }

  display.display();
}

void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String msg;
  for (unsigned int i = 0; i < length; i++) {
    msg += (char)payload[i];
  }
  int val = msg.toInt();
  if (msg.length() > 0 && val >= 0 && val <= 3) {
    remoteMlRisk = val;
    lastMlMs = millis();
    Serial.printf("# Remote ML Risk Override Received: %d (%s)\n", val, riskLabel(val));
  }
}

void connectWiFi() {
  Serial.print("# Connecting to WiFi ");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 8000) {
    delay(250);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print(" Connected! IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println(" Timed out (running offline serial mode).");
  }
}

void ensureMqttConnected() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (mqttClient.connected()) return;

  unsigned long now = millis();
  if (now - lastMqttRetryMs < 5000) return; // Retry every 5s max
  lastMqttRetryMs = now;

  String clientId = "esp32-crowd-" + String(random(100000, 999999));
  if (mqttClient.connect(clientId.c_str())) {
    Serial.println("# MQTT Connected to broker.");
    mqttClient.subscribe(TOPIC_ML_ALERT);
  }
}

void publishMqttTelemetry(const Telemetry& t) {
  if (!mqttClient.connected()) return;

  JsonDocument doc;
  doc["timestamp_ms"]   = t.timestamp_ms;
  doc["aerial_density"] = roundf(t.aerial_density * 100.0f) / 100.0f;
  doc["density_rate"]   = roundf(t.density_rate * 1000.0f) / 1000.0f;
  doc["entry_dist_cm"]  = roundf(t.entry_dist_cm * 10.0f) / 10.0f;
  doc["exit_dist_cm"]   = roundf(t.exit_dist_cm * 10.0f) / 10.0f;
  doc["net_inflow"]     = t.net_inflow;
  doc["pir_motion"]     = t.pir_motion;
  doc["temp_c"]         = roundf(t.temp_c * 10.0f) / 10.0f;
  doc["humidity_pct"]   = roundf(t.humidity_pct * 10.0f) / 10.0f;
  doc["heat_index_c"]   = roundf(t.heat_index_c * 10.0f) / 10.0f;
  doc["noise_db"]       = roundf(t.noise_db * 10.0f) / 10.0f;
  doc["vib_g"]          = roundf(t.vib_g * 1000.0f) / 1000.0f;
  doc["local_risk"]     = t.local_risk;
  doc["risk_label"]     = riskLabel(t.local_risk);

  char buffer[384];
  serializeJson(doc, buffer);
  mqttClient.publish(TOPIC_TELEMETRY, buffer);
}

void printCsvRow(const Telemetry& t) {
  Serial.printf(
    "%lu,%.2f,%.3f,%.1f,%.1f,%d,%d,%.1f,%.1f,%.1f,%.1f,%.3f,%d\n",
    t.timestamp_ms,
    t.aerial_density,
    t.density_rate,
    t.entry_dist_cm,
    t.exit_dist_cm,
    t.net_inflow,
    t.pir_motion,
    t.temp_c,
    t.humidity_pct,
    t.heat_index_c,
    t.noise_db,
    t.vib_g,
    t.local_risk
  );
}

// ======================= SETUP & MAIN LOOP =======================

void setup() {
  Serial.begin(115200);
  delay(200);

  // Configure GPIO directions
  pinMode(PIN_US_IN_TRIG,  OUTPUT);
  pinMode(PIN_US_IN_ECHO,  INPUT);
  pinMode(PIN_US_OUT_TRIG, OUTPUT);
  pinMode(PIN_US_OUT_ECHO, INPUT);
  pinMode(PIN_PIR,         INPUT);
  pinMode(PIN_LED_GREEN,   OUTPUT);
  pinMode(PIN_LED_YELLOW,  OUTPUT);
  pinMode(PIN_LED_RED,     OUTPUT);
  pinMode(PIN_BUZZER,      OUTPUT);

  // Configure 12-bit ADC attenuation for full 0 - 3.3V range
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  // Initialize shared I2C bus (GPIO 21 = SDA, GPIO 22 = SCL)
  Wire.begin(21, 22);

  dht.begin();

  if (mpu.begin(0x68)) {
    mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    hasMPU = true;
    Serial.println("# MPU6050 initialized at 0x68.");
  } else {
    Serial.println("# WARNING: MPU6050 not detected.");
  }

  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    hasOLED = true;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(10, 26);
    display.println("Initializing IoT...");
    display.display();
    Serial.println("# SSD1306 OLED initialized at 0x3C.");
  }

  connectWiFi();
  randomSeed(analogRead(PIN_POT_DENSITY) + micros());
  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttClient.setBufferSize(512); // Allow JSON telemetry payloads > 256 bytes
  mqttClient.setCallback(mqttCallback);
  ensureMqttConnected();

  // Print CSV Header so Serial output can be saved directly as a .csv file
  Serial.println("timestamp_ms,aerial_density,density_rate,entry_dist_cm,exit_dist_cm,net_inflow,pir_motion,temp_c,humidity_pct,heat_index_c,noise_db,vib_g,local_risk");
}

void loop() {
  ensureMqttConnected();
  mqttClient.loop();

  unsigned long now = millis();
  if (now - lastSampleMs < SAMPLE_INTERVAL_MS) {
    return;
  }
  float dtSec = (now - lastSampleMs) / 1000.0f;
  lastSampleMs = now;

  // 1. Read all sensors
  Telemetry t;
  t.timestamp_ms = now;

  int rawDensity = analogRead(PIN_POT_DENSITY); // 0..4095
  int rawNoise   = analogRead(PIN_POT_NOISE);   // 0..4095

  t.aerial_density = (rawDensity / 4095.0f) * 7.0f;           // 0.00 - 7.00 people/m^2
  t.noise_db       = 40.0f + (rawNoise / 4095.0f) * 70.0f;    // 40.0 - 110.0 dB
  t.density_rate   = (dtSec > 0.0f) ? (t.aerial_density - prevAerialDensity) / dtSec : 0.0f;
  prevAerialDensity = t.aerial_density;

  t.entry_dist_cm = readUltrasonicCm(PIN_US_IN_TRIG, PIN_US_IN_ECHO);
  t.exit_dist_cm  = readUltrasonicCm(PIN_US_OUT_TRIG, PIN_US_OUT_ECHO);
  updateGateCounters(t.entry_dist_cm, t.exit_dist_cm);
  t.net_inflow = inflowCount - outflowCount;

  t.pir_motion = digitalRead(PIN_PIR);

  float tempC = dht.readTemperature();
  float hum   = dht.readHumidity();
  t.temp_c       = isnan(tempC) ? 28.0f : tempC;
  t.humidity_pct = isnan(hum)   ? 55.0f : hum;
  t.heat_index_c = dht.computeHeatIndex(t.temp_c, t.humidity_pct, false);

  t.vib_g = readVibrationG();

  // 2. Evaluate risk (use remote ML prediction if active, else edge failsafe)
  if (remoteMlRisk >= 0 && millis() - lastMlMs > ML_TIMEOUT_MS) {
    remoteMlRisk = -1; // ML server stopped -> safely fall back to local rules
    Serial.println("# ML prediction timed out - using edge rules only.");
  }
  t.local_risk = evaluateLocalRisk(t);
  int effectiveRisk = (remoteMlRisk >= 0) ? max(t.local_risk, remoteMlRisk) : t.local_risk;

  // 3. Update local actuators & OLED
  updateActuators(effectiveRisk);
  updateOLED(t, effectiveRisk);

  // 4. Stream CSV to Serial + JSON to MQTT
  printCsvRow(t);
  publishMqttTelemetry(t);
}
