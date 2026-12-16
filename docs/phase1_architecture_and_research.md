# Phase 1: System Architecture, Sensor Rationale & Research Map

## 1. The Physics Behind Stampede Prediction (Why Density Alone Isn't Enough)

Research on crowd disasters (e.g., religious pilgrimages, concerts, stadium exits) shows that stampedes follow a measurable physical progression:

| Crowd Density (people / m²) | Physical State | Risk Level | Key Observable Signals |
|---|---|---|---|
| **< 2.0** | Free flow | **0 – Safe** | Normal walking speed, balanced entry/exit |
| **2.0 – 3.5** | Moderate congestion | **1 – Moderate** | Slower flow, rising inflow > outflow, slight temperature rise |
| **3.5 – 5.0** | High density / bottleneck | **2 – High** | Stop-and-go waves, elevated noise, rising heat index, barrier contact |
| **> 5.0** | Critical / crowd turbulence | **3 – Critical (Stampede Risk)** | Rapid density spike ($\Delta\rho/\Delta t > 0$), shockwaves/vibration, panic noise > 85 dB |

**Key Engineering Insight (Research Gap):**
- Fixed CCTV alone suffers from blind spots and occlusion in dense crowds *(Husman et al., 2021; DroneCrowd, 2021)*.
- Pure visual counting without ground environmental/physical context misses early stress indicators such as heat exhaustion, panic acoustics, and barrier pressure *(Qaraqe et al., 2024; Alzahrani & Algethami, 2025)*.
- **Our Proposed System** fuses **aerial drone crowd density estimates** with **ground IoT telemetry** on an **ESP32**, streams data via **MQTT**, and applies **Machine Learning** to classify risk and detect anomalies *before* a crush occurs.

---

## 2. Three-Layer System Architecture

```mermaid
flowchart LR
    subgraph L1["Layer 1: Sensing & Embedded Layer (Wokwi ESP32)"]
        US1["HC-SR04 Entry & Exit<br/>(Gate Flow Rate)"]
        PIR["PIR Sensor<br/>(Zone Motion)"]
        DHT["DHT22<br/>(Temp & Humidity)"]
        MPU["MPU6050 IMU<br/>(Barrier Vibration / Drone Tilt)"]
        POT1["Potentiometer 1<br/>(Sim. Drone Aerial Density)"]
        POT2["Potentiometer 2<br/>(Sim. Panic Noise dB)"]
        ESP["ESP32 DevKit v1<br/>(Sensor Fusion + Local Alert)"]
        OUT["OLED + RGB LEDs + Buzzer"]

        US1 --> ESP
        PIR --> ESP
        DHT --> ESP
        MPU --> ESP
        POT1 --> ESP
        POT2 --> ESP
        ESP --> OUT
    end

    subgraph L2["Layer 3: Cloud & Visualization Layer"]
        MQTT["MQTT Broker<br/>(HiveMQ / Mosquitto)"]
        NR["Node-RED Dashboard<br/>(Live Gauges, Charts, Alerts)"]
        CSV["Simulation Dataset<br/>(crowd_data.csv)"]
        ESP -- "Virtual Wi-Fi (JSON)" --> MQTT
        MQTT --> NR
        NR --> CSV
    end

    subgraph L3["Layer 2: Data Processing & AI/ML Layer (Python)"]
        FE["Feature Engineering<br/>(ΔDensity/Δt, Heat Index, Net Flow)"]
        ML["ML Models<br/>(RF, GB, SVM, LR, Isolation Forest)"]
        PRED["Risk Prediction &<br/>Anomaly Score"]
        CSV --> FE --> ML --> PRED
        PRED -. "Live Alert Topic" .-> MQTT
    end
```

---

## 3. Why Every Virtual Component Is Chosen (ESP32 Pin Plan Preview)

| Component (Wokwi) | Real-World Equivalent | Signal / Unit | Interface on ESP32 |
|---|---|---|---|
| **ESP32 DevKit v1** | Edge IoT gateway / drone companion MCU | Wi-Fi + processing | Core MCU |
| **2× HC-SR04** | Infrared/LiDAR gate counters | Distance (cm) → Inflow / Outflow | Digital GPIO (TRIG/ECHO) |
| **PIR Motion Sensor** | Ground zone activity detector | Binary motion (0/1) | Digital GPIO |
| **DHT22** | Ambient crowd microenvironment sensor | Temp (°C), Humidity (%) | 1-Wire Digital GPIO |
| **MPU6050** | Barrier shock / UAV IMU sensor | 3-axis accel ($g$), gyro | I2C (`SDA=21`, `SCL=22`) |
| **Slide Pot #1** | Drone YOLOv8/CSRNet aerial headcount feed | Mapped `0.0 – 7.0` people/m² | Analog ADC (`GPIO 34`) |
| **Slide Pot #2** | Acoustic panic / sound level sensor | Mapped `40 – 110` dB | Analog ADC (`GPIO 35`) |
| **SSD1306 OLED** | Local marshall status screen | Text readout | I2C (`SDA=21`, `SCL=22`) |
| **3× LEDs + Buzzer** | Local siren / zone indicator | Safe / Warn / Critical | Digital GPIO + PWM |

---

## 4. Which Research Papers to Read for Each Layer (2021–2026)

- **For Layer 1 (UAV + Aerial Density & Edge Hardware):**
  1. Husman et al. (2021), *MDPI Electronics* — `10.3390/electronics10232974`
  2. Ptak et al. (2022), *MDPI Remote Sensing* — `10.3390/rs14102288`
  3. Alhawsawi et al. (2024), *MDPI Remote Sensing* (YOLOv8 drone crowd counting) — `10.3390/rs16224175`
  4. Mei et al. (2024), *MDPI Drones* — `10.3390/drones8110616`
  5. Lyu et al. (2026), *MDPI Drones* (UAV swarm surveillance) — `10.3390/drones10070487`
  6. DroneCrowd Benchmark (2021), *IEEE/CVF CVPR* — `10.1109/CVPR46437.2021.00772`

- **For Layer 2 (ML Prediction & Stampede Anomaly Detection):**
  7. Bhuiyan et al. (2023), *Springer J. Big Data* (Optical flow + FCNN abnormal crowd movement) — `10.1186/s40537-023-00779-4`
  8. Alzahrani & Algethami (2025), *MDPI Electronics* (Isolation Forest + LSTM pilgrim crowd management) — `10.3390/electronics14132507`
  9. Survey on DL Real-Time Crowd Anomaly Detection (2024), *Springer* — `10.1007/s00779-021-01586-5`

- **For Layer 3 (IoT Sensing, Middleware & Cloud Dashboard):**
  10. Alamri (2022), *MDPI Sensors* (Cloud of Things tile-map crowd density) — `10.3390/s22093328`
  11. Qaraqe et al. (2024), *IEEE Access* (PublicVision smart surveillance) — `10.1109/ACCESS.2024.3366693`
  12. Gazis & Katsiri (2024), *MDPI Sensors* (IoT cloud middleware for crowd monitoring) — `10.3390/s24113643`
