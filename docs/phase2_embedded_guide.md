# Phase 2: Embedded Systems Learning Guide (ESP32 + Wokwi → Real Hardware)

This guide explains **why** the circuit and firmware in `wokwi/` are built the way they are, so you master embedded engineering concepts now and can seamlessly flash real hardware later.

---

## 1. How to Run Your Circuit in Wokwi Right Now

1. Go to [https://wokwi.com/projects/new/esp32](https://wokwi.com/projects/new/esp32).
2. Copy the contents of:
   - `wokwi/sketch.ino` → paste into Wokwi's **`sketch.ino`** tab.
   - `wokwi/diagram.json` → paste into Wokwi's **`diagram.json`** tab.
   - `wokwi/libraries.txt` → click the **Library Manager** tab in Wokwi (or create `libraries.txt`) and add those 7 libraries.
3. Click the green **Start Simulation (▶)** button.
4. Click on any virtual sensor while it is running to adjust values interactively:
   - Drag **`pot_density`** slider → simulates crowd density from `0.0` to `7.0 people/m²`.
   - Drag **`pot_noise`** slider → simulates crowd noise from `40` to `110 dB`.
   - Click **`us_entry` / `us_exit`** and slide distance `< 80 cm` then back `> 80 cm` → increments Entry/Exit counters!
   - Click **`imu1` (MPU6050)** and change acceleration values → simulates barrier pushing/vibration!
   - Click **`dht1`** → raise temperature & humidity to test Heat Index stress!

Watch the **SSD1306 OLED**, **Green/Yellow/Red LEDs**, **Buzzer**, and **Serial Monitor CSV rows** react in real time.

---

## 2. Five Key Embedded Engineering Lessons in This Code

### Lesson A: Why Potentiometers Are on GPIO 34 & 35 (ADC1 vs ADC2 Trap!)
The ESP32 has two Analog-to-Digital Converters: **ADC1** (GPIOs 32–39) and **ADC2** (GPIOs 0, 2, 4, 12–15, 25–27).
- On **real ESP32 hardware**, the Wi-Fi radio uses **ADC2** internally—so `analogRead()` on any ADC2 pin **fails while Wi-Fi is active**!
- By choosing **GPIO 34 and GPIO 35** (both on **ADC1**), your code works both in Wokwi AND on physical hardware with Wi-Fi enabled.
- Also note: ESP32's ADC is **12-bit**, meaning raw values range from `0` to `4095` ($2^{12} - 1$), which we map to physical units (`0–7 people/m²` and `40–110 dB`).

### Lesson B: Shared I2C Bus (2 Wires, Multiple Devices)
Both the **SSD1306 OLED** and the **MPU6050 IMU** connect to the exact same two pins: `GPIO 21 (SDA)` and `GPIO 22 (SCL)`.
- How doesn't their data collide? Every I2C chip has a unique 7-bit address:
  - SSD1306 OLED = **`0x3C`**
  - MPU6050 IMU = **`0x68`**
- The ESP32 (Master) addresses each slave by its hex address before reading/writing.

### Lesson C: Gravity Subtraction on the MPU6050
An accelerometer sitting completely still on a table does **not** read `0`—it reads `9.81 m/s²` (`1 g`) pointing downward due to Earth's gravity!
- In `readVibrationG()`, we compute the 3D vector magnitude:
  $$a_{\text{total}} = \sqrt{a_x^2 + a_y^2 + a_z^2}$$
- Then subtract gravity: $|a_{\text{total}} - 9.81| / 9.81$.
- Result: `0.00 g` at rest regardless of how the sensor is tilted, and sharp spikes (`> 0.3 g`) when crowds push against barriers or a drone hits turbulence.

### Lesson D: Non-Blocking Timing (`millis()`) & Edge Detection
- Notice we do **not** use `delay(1000)` in `loop()`. Blocking `delay()` would freeze MQTT `mqttClient.loop()` and drop incoming ML alert messages. Instead, we check `millis() - lastSampleMs >= 1000`.
- For ultrasonic gate counting, we use **rising-edge detection** (`entryBlocked && !prevEntryBlocked`) so one person standing in front of the sensor counts as `1` crossing instead of counting every second.

### Lesson E: Defense-in-Depth (Local Edge Failsafe + Remote ML)
In real safety-critical embedded systems (like stampede prevention), what if Wi-Fi drops?
- The ESP32 runs `evaluateLocalRisk()` locally so LEDs, OLED, and Buzzer still warn marshalls offline (`LOC` on OLED).
- When connected (`NET` on OLED), it publishes JSON over MQTT and listens on `ml_alert` for the smarter Python ML prediction, taking `max(local_risk, remoteMlRisk)` so safety is never compromised.

---

## 3. Hardware Migration Checklist (For When You Build It Physically Later!)

When you buy real parts after mastering the simulation, keep these 4 physical electronics rules in mind:
1. **HC-SR04 Voltage Divider:** Real HC-SR04 modules run on `5V` and output a `5V` pulse on `ECHO`, while ESP32 GPIOs are **3.3V tolerant only**. Add a simple `1kΩ + 2kΩ` resistor voltage divider on each `ECHO` pin (or buy `3.3V`-compatible `HC-SR04P` / `VL53L0X` ToF sensors).
2. **Real Drone Vision Input:** Replace `pot_density` with a **Raspberry Pi / Jetson Nano + Camera running YOLOv8/CSRNet** (or ESP32-CAM) sending real `aerial_density` over Serial/MQTT to the ESP32.
3. **Real Acoustic Sensor:** Replace `pot_noise` with a **MAX9814 / KY-037 analog microphone module** wired to GPIO 35.
4. **Power Supply:** Power sensors from an external regulated `5V` rail sharing a common `GND` with the ESP32 so Wi-Fi current spikes (~300–400 mA) don't brown out the MCU.
