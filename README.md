# Intelligent Crowd Density & Stampede Prediction System

**Autonomous Drones (Simulated) · ESP32 IoT (Wokwi) · MQTT · Machine Learning (Python) · Real-Time Command Center**

An end-to-end simulation-based IoT & Machine Learning system that monitors crowd density, acoustic panic noise, barrier vibration, heat stress, and gate inflow to predict stampede risk **before** a crush occurs.

## System Architecture (3 Layers)

1. **Sensing & Embedded Layer (`wokwi/`)** — ESP32 DevKit v1 (Arduino C++) with virtual sensors (`pot_density` UAV feed, `pot_noise` acoustic panic, 2× `HC-SR04` gate counters, `PIR`, `DHT22`, `MPU6050` IMU), local failsafe alerts (`SSD1306` OLED, LEDs, Buzzer), and Wi-Fi/MQTT telemetry.
2. **Data Processing & AI/ML Layer (`ml/`)** — Google Colab & Python `scikit-learn` pipeline comparing 6 supervised classifiers (Random Forest, Gradient Boosting, KNN, SVM, Decision Tree, Logistic Regression) plus unsupervised Isolation Forest anomaly detection, achieving **89.64% F1-score** (Random Forest) on 541 simulated telemetry readings across 253 unique sensor states.
3. **Cloud & Visualization Layer (`dashboard/`)** — Real-time Node.js + MQTT web command center with dark/light themes, live sensor monitoring, demo replay of recorded data, interactive Mermaid architecture flowcharts, AI results explorer, and automatic CSV recording.

## Project Structure

```text
crowd-stampede-iot/
├── wokwi/                 # ESP32 firmware (sketch.ino), circuit (diagram.json), libraries.txt
├── dashboard/             # Node.js MQTT backend + Command Center web UI (HTML/CSS/JS)
├── data/                  # Recorded Wokwi telemetry dataset (541 rows, 4 risk classes)
├── ml/                    # Colab notebooks, Python training script & 300-DPI IEEE figures
├── nodered/               # Importable Node-RED MQTT-to-CSV flow
├── docs/                  # Architecture notes, embedded guide & 12-paper literature table
└── render.yaml            # One-click free web deployment config for Render.com
```

## Quick Start (Run Locally)

```bash
cd dashboard
npm install
npm start
```

Then open `http://localhost:3000` in your browser and click **▶ Play demo** (or run the Wokwi ESP32 simulation in `wokwi/` for live MQTT telemetry).

## Deploy Live for Free (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → choose this GitHub repo (`main` branch, main file `streamlit_app.py`).
3. Click **Deploy** — Streamlit builds from `requirements.txt` and gives you a permanent public URL!

*(Optional: `render.yaml` is also included if you want to host the Node.js MQTT dashboard on [render.com](https://render.com).)*
