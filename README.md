# CrowdGuard — Intelligent Crowd Density & Stampede Prediction System

**Live App:** https://crowd-stampede-iot-8cznnndf7ymib4rzvzzdgj.streamlit.app/

An end-to-end IoT, Embedded Systems, and Machine Learning project that fuses simulated aerial drone crowd density with low-cost ground ESP32 sensors over MQTT to predict stampede risk **before** a crush occurs.

---

## Key Highlights

- **Closed-Loop Edge + Cloud Safety:** ESP32 computes fast on-device failsafe rules (LEDs, OLED, Buzzer) while streaming 1 Hz JSON telemetry over MQTT (`broker.hivemq.com`) to a live Random Forest AI model that returns predictions (`[ML]` on OLED).
- **Real Simulation Dataset:** 541 live-recorded Wokwi readings across 253 unique sensor states and 4 risk levels (`Safe`, `Moderate`, `High`, `Critical`).
- **6 Supervised ML Models + Isolation Forest:** Evaluated under leak-free 75/25 splits and realistic hardware sensor noise; **Random Forest achieved 89.64% F1-Score** (`0.063 ms/sample`), while **Decision Tree** reached `0.0028 ms/sample`.
- **Dual Command Centers:** Deployed publicly on **Streamlit Community Cloud** (with interactive demo sliders + live MQTT hardware mode + Dark/Light themes) and a local **Node.js Gridline Command Center** (`dashboard/`).

---

## System & Circuit Architecture

![ESP32 Wokwi Circuit Schematic](docs/esp32_circuit_diagram.png)

### Three-Layer Design
1. **Sensing & Embedded (`wokwi/`)** — ESP32 DevKit v1 (Arduino C++), Drone Density (`GPIO 34`), Panic Noise (`GPIO 35`), 2× HC-SR04 Gate Counters (`18/19`, `16/17`), DHT22 (`GPIO 4`), PIR (`GPIO 27`), MPU6050 IMU (`I2C 0x68`), SSD1306 OLED (`I2C 0x3C`), Status LEDs (`25/26/33`), Piezo Buzzer (`32`).
2. **Data Processing & AI (`ml/`)** — Outlier cleaning, engineered Stress Index, 5-fold Stratified Group CV, 6 classifiers + Isolation Forest, and 300-DPI evaluation figures.
3. **Cloud & Visualization (`streamlit_app.py`, `dashboard/`)** — MQTT telemetry & `ml_alert` feedback loop, live charts, dataset explorer, and automatic CSV logging.

---

## Model Comparison Results

![ML Model Comparison](ml/outputs/fig3_model_comparison.png)

| Rank | Model | 5-Fold CV (%) | Test Accuracy (%) | Weighted F1 (%) | Inference / Sample |
|---|---|---|---|---|---|
| 1 | **Random Forest** | 89.90 | **89.65** | **89.64** | 0.0630 ms |
| 2 | Gradient Boosting | 90.20 | 89.28 | 89.29 | 0.0145 ms |
| 3 | K-Nearest Neighbors | 87.68 | 88.54 | 88.51 | 0.0220 ms |
| 4 | SVM (RBF Kernel) | 89.59 | 87.80 | 87.81 | 0.0459 ms |
| 5 | Decision Tree | 85.34 | 85.77 | 85.78 | **0.0028 ms** |
| 6 | Logistic Regression | 82.26 | 82.07 | 82.00 | 0.0045 ms |

---

## Repository Structure

```text
crowd-stampede-iot/
├── streamlit_app.py       # Public Streamlit Cloud app (Demo + Live MQTT Hardware + AI)
├── requirements.txt       # Python dependencies for Streamlit Cloud
├── wokwi/                 # ESP32 Arduino C++ firmware (sketch.ino), diagram.json, libraries.txt
├── dashboard/             # Local Node.js MQTT Command Center & CSV auto-recorder
├── data/                  # Recorded 541-row Wokwi telemetry CSV dataset
├── ml/                    # Colab notebooks, Python training script, trained model & 7 figures
├── nodered/               # Importable Node-RED MQTT-to-CSV flow
└── docs/                  # Circuit diagram PNG, architecture notes & 12-paper study table
```

## Quick Start

- **Try Live Online:** https://crowd-stampede-iot-8cznnndf7ymib4rzvzzdgj.streamlit.app/
- **Run Local Node.js Dashboard:**
  ```bash
  cd dashboard
  npm install
  npm start
  ```
