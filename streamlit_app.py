"""
CrowdGuard — Intelligent Crowd Density & Stampede Prediction Command Center
Streamlit Cloud deployment entry point (streamlit_app.py)

Supports BOTH:
1. Interactive Simulator (Demo) — sliders & presets running your trained Random Forest AI live.
2. Live Hardware / Wokwi (MQTT) — connects directly to real ESP32 hardware or Wokwi over MQTT,
   runs your Random Forest AI on live sensor streams, and optionally sends ML alerts back to ESP32!
"""

from collections import deque
from datetime import datetime
from pathlib import Path
import json
import random
import threading
import time

import joblib
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import RandomForestClassifier

# ============================ PAGE CONFIG ============================
st.set_page_config(
    page_title="CrowdGuard · Stampede Prediction Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "crowd_simulation_data.csv"
OUTPUTS_DIR = BASE_DIR / "ml" / "outputs"
MODEL_PATH = OUTPUTS_DIR / "best_stampede_model.pkl"
RESULTS_CSV = OUTPUTS_DIR / "model_comparison_results.csv"
CIRCUIT_IMG = BASE_DIR / "docs" / "esp32_circuit_diagram.png"

DEFAULT_MQTT_BROKER = "broker.hivemq.com"
DEFAULT_MQTT_TOPIC = "crowd_stampede/amiisha11/zone1/telemetry"

RISK_NAMES = {0: "SAFE", 1: "MODERATE", 2: "HIGH", 3: "CRITICAL"}
RISK_COLORS = {0: "#22c55e", 1: "#eab308", 2: "#f97316", 3: "#ef4444"}
RISK_ACTIONS = {
    0: "Normal monitoring — crowd flow is within safe limits.",
    1: "Watch entry gates — density and inflow are rising.",
    2: "Divert crowd & start PA announcements — bottleneck forming.",
    3: "IMMEDIATE ACTION: Open emergency exits and halt inflow!",
}
FEATURES = [
    "aerial_density",
    "density_rate",
    "noise_db",
    "vib_g",
    "temp_c",
    "humidity_pct",
    "heat_index_c",
    "stress_index",
]

# Theme CSS is injected after reading the sidebar Light Mode toggle below.


# ============================ DATA & MODEL HELPERS ============================
def compute_heat_index(temp_c: float, hum: float) -> float:
    return round(min(55.0, temp_c + 0.1 * hum - 1.5), 1)


def compute_stress_index(dens: float, noise: float, vib: float, heat: float) -> float:
    return (
        (dens / 7.0) * 0.45
        + ((noise - 40.0) / 70.0) * 0.25
        + (min(max(vib, 0.0), 1.5) / 1.5) * 0.20
        + (min(max((heat - 20.0) / 30.0, 0.0), 1.0)) * 0.10
    )


def evaluate_edge_rules(dens: float, rate: float, noise: float, vib: float, heat: float):
    pts_d = 4 if dens >= 5.0 else (2 if dens >= 3.5 else (1 if dens >= 2.0 else 0))
    pts_r = 2 if rate >= 0.40 else (1 if rate >= 0.20 else 0)
    pts_n = 2 if noise >= 90.0 else (1 if noise >= 78.0 else 0)
    pts_v = 2 if vib >= 0.60 else (1 if vib >= 0.25 else 0)
    pts_h = 1 if heat >= 38.0 else 0
    total = pts_d + pts_r + pts_n + pts_v + pts_h
    cls = 3 if (total >= 6 or dens >= 5.2) else (2 if total >= 4 else (1 if total >= 2 else 0))
    breakdown = pd.DataFrame(
        [
            {"Sensor": "Crowd Density", "Value": f"{dens:.2f} p/m²", "Points": pts_d, "Rule": "≥2.0 (+1), ≥3.5 (+2), ≥5.0 (+4)"},
            {"Sensor": "Surge Rate", "Value": f"{rate:.2f} /s", "Points": pts_r, "Rule": "≥0.2 (+1), ≥0.4 (+2)"},
            {"Sensor": "Panic Noise", "Value": f"{noise:.1f} dB", "Points": pts_n, "Rule": "≥78 (+1), ≥90 (+2)"},
            {"Sensor": "Barrier Vibration", "Value": f"{vib:.2f} g", "Points": pts_v, "Rule": "≥0.25 (+1), ≥0.60 (+2)"},
            {"Sensor": "Heat Index", "Value": f"{heat:.1f} °C", "Points": pts_h, "Rule": "≥38 °C (+1)"},
        ]
    )
    return cls, total, breakdown


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["temp_c_clean"] = df["temp_c"].clip(15.0, 45.0)
    df["heat_index_clean"] = np.where(
        df["heat_index_c"] > 60.0,
        df["temp_c_clean"] + 0.1 * df["humidity_pct"] - 1.5,
        df["heat_index_c"],
    )
    df["stress_index"] = [
        compute_stress_index(d, n, v, h)
        for d, n, v, h in zip(df["aerial_density"], df["noise_db"], df["vib_g"], df["heat_index_clean"])
    ]
    df["risk_name"] = df["local_risk"].map(RISK_NAMES)
    return df


@st.cache_resource
def load_or_train_model(df: pd.DataFrame):
    if MODEL_PATH.exists():
        try:
            mdl = joblib.load(MODEL_PATH)
            test_row = pd.DataFrame([[2.0, 0.0, 60.0, 0.0, 28.0, 55.0, 32.0, 0.25]], columns=FEATURES)
            mdl.predict(test_row)
            return mdl, "Loaded saved Random Forest (best_stampede_model.pkl)"
        except Exception:
            pass

    rng = np.random.default_rng(42)
    frames = []
    clean = df.copy()
    clean["temp_c"] = clean["temp_c_clean"]
    clean["heat_index_c"] = clean["heat_index_clean"]
    frames.append(clean)
    for _ in range(3):
        noisy = clean.copy()
        n = len(clean)
        noisy["aerial_density"] = np.clip(noisy["aerial_density"] + rng.normal(0, 0.45, n), 0.0, 7.5)
        noisy["density_rate"] = noisy["density_rate"] + rng.normal(0, 0.08, n)
        noisy["noise_db"] = np.clip(noisy["noise_db"] + rng.normal(0, 4.5, n), 40.0, 115.0)
        noisy["vib_g"] = np.clip(noisy["vib_g"] + rng.normal(0, 0.10, n), 0.0, 2.0)
        noisy["temp_c"] = np.clip(noisy["temp_c"] + rng.normal(0, 1.0, n), 15.0, 45.0)
        noisy["humidity_pct"] = np.clip(noisy["humidity_pct"] + rng.normal(0, 3.0, n), 10.0, 100.0)
        noisy["heat_index_c"] = np.clip(noisy["heat_index_c"] + rng.normal(0, 1.2, n), 15.0, 55.0)
        noisy["stress_index"] = [
            compute_stress_index(d, ns, v, h)
            for d, ns, v, h in zip(noisy["aerial_density"], noisy["noise_db"], noisy["vib_g"], noisy["heat_index_c"])
        ]
        frames.append(noisy)

    train_df = pd.concat(frames, ignore_index=True)
    rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    rf.fit(train_df[FEATURES], train_df["local_risk"].astype(int))
    return rf, "Random Forest trained live from your 541-row Wokwi dataset"


# ============================ LIVE MQTT HARDWARE LISTENER ============================
class MqttHardwareBridge:
    """Thread-safe background MQTT listener for real ESP32 hardware & Wokwi."""

    def __init__(self, broker: str, topic: str):
        self.broker = broker
        self.topic = topic
        self.alert_topic = topic.replace("/telemetry", "/ml_alert") if topic.endswith("/telemetry") else topic + "/ml_alert"
        self.lock = threading.Lock()
        self.connected = False
        self.error = None
        self.latest = None
        self.last_rx_ts = 0.0
        self.history = deque(maxlen=60)
        self.msg_count = 0
        self.client = None
        self._start()

    def _start(self):
        def on_connect(client, userdata, flags, reason_code, properties):
            with self.lock:
                self.connected = (reason_code == 0)
                self.error = None if self.connected else f"Broker code: {reason_code}"
            if self.connected:
                client.subscribe(self.topic)

        def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
            with self.lock:
                self.connected = False

        def on_message(client, userdata, msg):
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
                raw_t = float(payload.get("temp_c", 28.0))
                hum = float(payload.get("humidity_pct", 55.0))
                temp_c = float(np.clip(raw_t, 15.0, 45.0))
                raw_h = float(payload.get("heat_index_c", temp_c))
                heat = compute_heat_index(temp_c, hum) if (raw_h > 60.0 or raw_t != temp_c) else raw_h
                rec = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "aerial_density": float(payload.get("aerial_density", 0.0)),
                    "density_rate": float(payload.get("density_rate", 0.0)),
                    "noise_db": float(payload.get("noise_db", 40.0)),
                    "vib_g": float(payload.get("vib_g", 0.0)),
                    "temp_c": temp_c,
                    "humidity_pct": hum,
                    "heat_index_c": heat,
                    "net_inflow": int(payload.get("net_inflow", 0)),
                    "pir_motion": int(payload.get("pir_motion", 0)),
                    "local_risk": int(payload.get("local_risk", 0)),
                }
                with self.lock:
                    self.latest = rec
                    self.last_rx_ts = time.time()
                    self.msg_count += 1
                    self.history.append(rec)
            except Exception:
                pass

        cid = f"crowdguard-st-{random.randint(100000, 999999)}"
        try:
            c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
            c.on_connect = on_connect
            c.on_disconnect = on_disconnect
            c.on_message = on_message
            c.connect_async(self.broker, 1883, keepalive=60)
            c.loop_start()
            self.client = c
        except Exception as e:
            with self.lock:
                self.error = str(e)

    def publish_ml_alert(self, risk_level: int):
        if self.client and self.connected:
            try:
                self.client.publish(self.alert_topic, str(int(risk_level)))
            except Exception:
                pass

    def snapshot(self):
        with self.lock:
            return {
                "connected": self.connected,
                "error": self.error,
                "latest": dict(self.latest) if self.latest else None,
                "age_s": (time.time() - self.last_rx_ts) if self.last_rx_ts else None,
                "history": list(self.history),
                "msg_count": self.msg_count,
            }


@st.cache_resource
def get_mqtt_bridge(broker: str, topic: str) -> MqttHardwareBridge:
    return MqttHardwareBridge(broker, topic)


df = load_dataset()
model, model_status = load_or_train_model(df)

# ============================ SIDEBAR CONTROLS ============================
with st.sidebar:
    st.markdown("## CrowdGuard")
    st.caption("Zone 1 · Main Gate · ESP32 + Drone + ML")
    light_mode = st.toggle("Light Mode", value=False)
    st.divider()

    mode = st.radio(
        "Data Source",
        ["Interactive Simulator (Demo)", "Live Hardware / Wokwi (MQTT)"],
        help="Use Demo sliders anytime, or switch to Live MQTT to connect a real ESP32 or Wokwi simulation.",
    )

    st.divider()

    if mode == "Interactive Simulator (Demo)":
        st.markdown("### Sensor Sliders")
        preset = st.selectbox(
            "Quick Scenario Preset",
            ["Custom", "Safe Crowd", "Moderate Congestion", "High Risk Bottleneck", "Critical Stampede Surge"],
        )
        presets = {
            "Safe Crowd": (1.2, 0.02, 54.0, 0.03, 27.0, 50.0),
            "Moderate Congestion": (2.7, 0.10, 68.0, 0.12, 31.0, 60.0),
            "High Risk Bottleneck": (4.3, 0.25, 84.0, 0.38, 36.0, 72.0),
            "Critical Stampede Surge": (6.2, 0.55, 102.0, 0.85, 39.0, 80.0),
        }
        p_d, p_r, p_n, p_v, p_t, p_h = presets.get(preset, (2.4, 0.05, 62.0, 0.08, 30.0, 58.0))

        density = st.slider("Drone Crowd Density (p/m²)", 0.0, 7.0, float(p_d), 0.1)
        surge = st.slider("Density Surge Rate (p/m²/s)", -0.5, 1.0, float(p_r), 0.05)
        noise = st.slider("Acoustic Panic Noise (dB)", 40.0, 110.0, float(p_n), 1.0)
        vib = st.slider("Barrier Vibration (g)", 0.0, 1.5, float(p_v), 0.05)
        temp = st.slider("Temperature (°C)", 18.0, 45.0, float(p_t), 0.5)
        hum = st.slider("Humidity (%)", 20.0, 95.0, float(p_h), 1.0)
        mqtt_topic = DEFAULT_MQTT_TOPIC
        send_back_ml = False
    else:
        st.markdown("### Live Hardware (MQTT)")
        mqtt_broker = st.text_input("MQTT Broker", value=DEFAULT_MQTT_BROKER)
        mqtt_topic = st.text_input("Telemetry Topic", value=DEFAULT_MQTT_TOPIC)
        send_back_ml = st.checkbox(
            "Send AI prediction back to ESP32",
            value=True,
            help="Publishes Random Forest prediction (0–3) to ml_alert so the ESP32 OLED displays [ML].",
        )
        st.caption(
            "Works with **Wokwi** or a **physical ESP32** flashed with `wokwi/sketch.ino` "
            "(just update Wi-Fi SSID/password on a real ESP32)."
        )

    st.divider()
    st.caption("Active Model: Random Forest")

# Apply Dark / Light Theme CSS + Smooth UI Animations + Plotly template
PLOTLY_TEMPLATE = "plotly_white" if light_mode else "plotly_dark"
shimmer_grad = (
    "linear-gradient(90deg, #00ABE4, #60d5ff, #0077a8, #00ABE4)"
    if light_mode
    else "linear-gradient(90deg, #ffffff, #52525b, #ffffff, #52525b)"
)
st.markdown(
    f"""
    <style>
      @keyframes fadeUp {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to   {{ opacity: 1; transform: translateY(0); }}
      }}
      @keyframes shimmerBar {{
        0%   {{ background-position: 0% 50%; }}
        100% {{ background-position: 200% 50%; }}
      }}
      @keyframes critPulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.38); }}
        50%      {{ box-shadow: 0 0 22px 4px rgba(239, 68, 68, 0.28); }}
      }}
      @keyframes highPulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(249, 115, 22, 0.25); }}
        50%      {{ box-shadow: 0 0 16px 2px rgba(249, 115, 22, 0.20); }}
      }}
      @keyframes livePing {{
        0%   {{ transform: scale(1); opacity: 0.9; }}
        70%  {{ transform: scale(2.1); opacity: 0; }}
        100% {{ transform: scale(2.1); opacity: 0; }}
      }}

      /* Animated top accent ribbon */
      [data-testid="stAppViewContainer"]::before {{
        content: "";
        position: fixed; top: 0; left: 0; right: 0; height: 3px; z-index: 9999;
        background: {shimmer_grad};
        background-size: 200% 100%;
        animation: shimmerBar 4s linear infinite;
      }}

      /* Smooth entrance & hover lift on cards */
      .risk-card, .arch-card, .guide-box, .decision-box, .status-box, .circuit-wrap {{
        animation: fadeUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
      }}
      .arch-card:hover, .guide-box:hover, .decision-box:hover {{
        transform: translateY(-3px);
        box-shadow: 0 8px 22px rgba(0, 171, 228, 0.14);
      }}
      [data-testid="stMetric"] {{
        animation: fadeUp 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
        transition: transform 0.2s ease;
      }}
      [data-testid="stMetric"]:hover {{
        transform: translateY(-2px);
      }}
      [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {{
        transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
      }}
      [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0, 171, 228, 0.22);
      }}
      [data-testid="stImage"] img {{
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        border-radius: 8px;
      }}
      [data-testid="stImage"] img:hover {{
        transform: scale(1.015);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.14);
      }}

      /* Risk-specific animated glow */
      .risk-crit {{ animation: fadeUp 0.35s ease both, critPulse 1.6s ease-in-out infinite; }}
      .risk-high {{ animation: fadeUp 0.35s ease both, highPulse 2.4s ease-in-out infinite; }}

      /* Pulsing live connection indicator dot */
      .live-dot {{
        display: inline-block; position: relative;
        width: 9px; height: 9px; border-radius: 50%;
        background: #22c55e; margin-right: 9px; vertical-align: middle;
      }}
      .live-dot::after {{
        content: ""; position: absolute; inset: 0; border-radius: 50%;
        background: #22c55e; animation: livePing 1.6s cubic-bezier(0, 0, 0.2, 1) infinite;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)
if light_mode:
    st.markdown(
        """
        <style>
          .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #E9F1FA !important; color: #0f172a !important;
          }
          [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
            background-color: #FFFFFF !important; color: #0f172a !important;
            border-right: 1px solid #c7ddf5;
          }
          .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label,
          [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
          [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
            color: #0f172a !important;
          }
          [data-testid="stMetricValue"] { font-size: 1.7rem !important; }
          [data-baseweb="tab-list"] {
            background: #FFFFFF !important; border: 1px solid #c7ddf5 !important;
            border-radius: 12px !important; padding: 5px 8px !important; gap: 6px !important;
            box-shadow: 0 2px 8px rgba(0,171,228,0.07);
          }
          button[data-baseweb="tab"] {
            border-radius: 8px !important; padding: 8px 16px !important; border-bottom: none !important;
          }
          button[data-baseweb="tab"] p {
            font-weight: 700 !important; font-size: 0.94rem !important; color: #334155 !important;
          }
          button[data-baseweb="tab"][aria-selected="true"] {
            background: #00ABE4 !important; border-bottom: none !important;
          }
          button[data-baseweb="tab"][aria-selected="true"] p {
            color: #FFFFFF !important; font-weight: 700 !important;
          }
          [data-testid="stToggle"] label p { font-weight: 700 !important; color: #0f172a !important; }
          [data-testid="stToggle"] [role="checkbox"] {
            border: 1.5px solid #00ABE4 !important;
          }
          [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important; border-color: #c7ddf5 !important;
          }
          .risk-card {
            padding: 18px 22px; border-radius: 12px;
            border: 1px solid #c7ddf5; background: #FFFFFF;
            margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,171,228,0.08);
          }
          .risk-title { font-size: 1.75rem; font-weight: 800; margin: 4px 0; }
          .risk-sub { color: #334155 !important; font-size: 0.95rem; }
          .eyebrow { color: #00ABE4 !important; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; }
          .arch-card {
            background: #FFFFFF; border: 1px solid #c7ddf5; border-radius: 12px;
            padding: 16px 18px; height: 100%; box-shadow: 0 2px 8px rgba(0,171,228,0.07);
          }
          .arch-head {
            padding: 9px 13px; border-radius: 8px; font-weight: 700; font-size: 0.95rem; margin-bottom: 12px;
          }
          .arch-h1 { background: #E9F1FA; color: #0077a8 !important; border: 1px solid #00ABE4; }
          .arch-h2 { background: #00ABE4; color: #FFFFFF !important; border: 1px solid #0095c7; }
          .arch-h3 { background: #E9F1FA; color: #0f172a !important; border: 1px solid #9ec9f2; }
          .arch-card ul { margin: 0; padding-left: 18px; color: #1e293b !important; font-size: 0.92rem; line-height: 1.65; }
          .arch-card li { color: #1e293b !important; }
          .guide-box {
            background: #FFFFFF; border: 1px solid #c7ddf5; border-left: 4px solid #00ABE4; border-radius: 12px;
            padding: 18px 22px; margin-bottom: 16px; box-shadow: 0 2px 8px rgba(0,171,228,0.07);
          }
          .guide-box h3 { margin: 0 0 10px; font-size: 1.15rem; color: #0077a8 !important; }
          .guide-box p, .guide-box li { color: #1e293b !important; line-height: 1.65; font-size: 0.95rem; }
          .guide-box ul, .guide-box ol { margin: 0; padding-left: 20px; }
          .decision-box {
            background: #FFFFFF; border: 1px solid #00ABE4; border-left: 4px solid #00ABE4; border-radius: 10px;
            padding: 14px 16px; margin-top: 10px; line-height: 1.7; font-size: 0.92rem;
            color: #0f172a !important; box-shadow: 0 2px 6px rgba(0,171,228,0.08);
          }
          .decision-box .dec-title { font-weight: 700; color: #00ABE4 !important; margin-bottom: 4px; }
          .decision-box div { color: #0f172a !important; }
          [data-testid="stMetricDelta"] {
            background-color: #FFFFFF !important;
            color: #0077a8 !important;
            border: 1px solid #00ABE4;
            border-radius: 999px;
            padding: 2px 10px;
            width: fit-content;
          }
          [data-testid="stMetricDelta"] svg { fill: #00ABE4 !important; }
          [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
            background-color: #00ABE4 !important;
            color: #FFFFFF !important;
            border: 1px solid #0095c7 !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 6px 18px !important;
          }
          [data-testid="stButton"] button p, [data-testid="stButton"] button span,
          [data-testid="stDownloadButton"] button p, [data-testid="stDownloadButton"] button span {
            color: #FFFFFF !important; font-weight: 700 !important;
          }
          [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
            background-color: #0095c7 !important;
            border-color: #0077a8 !important;
          }
          [data-testid="stTextInput"] input, [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0f172a !important;
            border: 1px solid #9ec9f2 !important;
          }
          .stApp code {
            background-color: #E9F1FA !important;
            color: #0077a8 !important;
            padding: 2px 6px; border-radius: 5px;
          }
          .status-box {
            border-radius: 10px; padding: 14px 18px; margin-bottom: 14px;
            font-size: 0.93rem; line-height: 1.65;
          }
          .status-ok   { background: #FFFFFF; border: 1px solid #00ABE4; border-left: 4px solid #00ABE4; color: #0f172a !important; }
          .status-info { background: #FFFFFF; border: 1px solid #c7ddf5; border-left: 4px solid #00ABE4; color: #0f172a !important; }
          .status-warn { background: #FFFFFF; border: 1px solid #f59e0b; border-left: 4px solid #f59e0b; color: #78350f !important; }
          .status-err  { background: #FFFFFF; border: 1px solid #ef4444; border-left: 4px solid #ef4444; color: #991b1b !important; }
          .status-box strong, .status-box li, .status-box div { color: inherit !important; }
          .status-box ol { margin: 8px 0 0; padding-left: 20px; }
          .circuit-wrap {
            background: #FFFFFF; border: 1px solid #c7ddf5; border-radius: 12px;
            padding: 16px; margin: 12px 0 18px; overflow-x: auto;
            box-shadow: 0 2px 8px rgba(0,171,228,0.07);
          }
          .q-footer {
            margin-top: 32px; padding: 14px 18px; border-top: 1px solid #c7ddf5;
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
            color: #475569; font-size: 0.82rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
          .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #000000 !important; color: #FFFFFF !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
          }
          [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
            background-color: #070707 !important; color: #FFFFFF !important;
            border-right: 1px solid #1f1f22;
          }
          .stApp h1, .stApp h2, .stApp h3 {
            color: #FFFFFF !important; letter-spacing: -0.02em; font-weight: 700;
          }
          .stApp p, .stApp li, .stApp label, [data-testid="stMetricValue"] {
            color: #F4F4F5 !important;
          }
          [data-testid="stMetricValue"] { font-size: 1.7rem !important; }
          [data-testid="stMetricLabel"] { color: #A1A1AA !important; text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.72rem; }
          [data-baseweb="tab-list"] {
            background: #09090b !important; border: 1px solid #27272a !important;
            border-radius: 12px !important; padding: 5px 8px !important; gap: 6px !important;
          }
          button[data-baseweb="tab"] {
            border-radius: 8px !important; padding: 8px 16px !important; border-bottom: none !important;
          }
          button[data-baseweb="tab"] p {
            color: #a1a1aa !important; font-weight: 700 !important; font-size: 0.94rem !important;
          }
          button[data-baseweb="tab"][aria-selected="true"] {
            background: #FFFFFF !important; border-bottom: none !important;
          }
          button[data-baseweb="tab"][aria-selected="true"] p {
            color: #000000 !important; font-weight: 700 !important;
          }
          .risk-card {
            padding: 20px 24px; border-radius: 14px;
            border: 1px solid #27272a; background: #09090b;
            margin-bottom: 16px;
          }
          .risk-title { font-size: 1.85rem; font-weight: 800; margin: 4px 0; letter-spacing: -0.02em; }
          .risk-sub { color: #a1a1aa; font-size: 0.95rem; }
          .eyebrow { color: #71717a; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; }
          .arch-card {
            background: #09090b; border: 1px solid #27272a; border-radius: 14px;
            padding: 18px 20px; height: 100%;
          }
          .arch-card:hover { border-color: #52525b !important; }
          .arch-head {
            padding: 9px 14px; border-radius: 999px; font-weight: 600; font-size: 0.85rem; margin-bottom: 14px;
            letter-spacing: 0.02em; text-align: center;
          }
          .arch-h1 { background: #141417; color: #FFFFFF; border: 1px solid #3f3f46; }
          .arch-h2 { background: #FFFFFF; color: #000000; border: 1px solid #FFFFFF; }
          .arch-h3 { background: #141417; color: #e4e4e7; border: 1px solid #3f3f46; }
          .arch-card ul { margin: 0; padding-left: 18px; color: #d4d4d8; font-size: 0.9rem; line-height: 1.7; }
          .guide-box {
            background: #09090b; border: 1px solid #27272a; border-radius: 14px;
            padding: 20px 24px; margin-bottom: 16px;
          }
          .guide-box:hover { border-color: #52525b !important; }
          .guide-box h3 { margin: 0 0 10px; font-size: 1.1rem; color: #FFFFFF !important; }
          .guide-box p, .guide-box li { color: #a1a1aa; line-height: 1.68; font-size: 0.94rem; }
          .guide-box ul, .guide-box ol { margin: 0; padding-left: 20px; }
          .decision-box {
            background: #09090b; border: 1px solid #27272a; border-left: 3px solid #FFFFFF; border-radius: 12px;
            padding: 15px 18px; margin-top: 10px; line-height: 1.75; font-size: 0.92rem;
            color: #e4e4e7;
          }
          .decision-box .dec-title { font-weight: 700; color: #FFFFFF; margin-bottom: 4px; text-transform: uppercase; font-size: 0.78rem; letter-spacing: 0.08em; }
          [data-testid="stMetricDelta"] {
            background-color: #141417 !important;
            color: #FFFFFF !important;
            border: 1px solid #3f3f46;
            border-radius: 999px;
            padding: 2px 10px;
            width: fit-content;
          }
          [data-testid="stMetricDelta"] svg { fill: #FFFFFF !important; }
          [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
            background-color: #FFFFFF !important;
            color: #000000 !important;
            border: 1px solid #FFFFFF !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 6px 18px !important;
          }
          [data-testid="stButton"] button p, [data-testid="stButton"] button span,
          [data-testid="stDownloadButton"] button p, [data-testid="stDownloadButton"] button span {
            color: #000000 !important; font-weight: 700 !important;
          }
          [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
            background-color: #e4e4e7 !important;
            border-color: #e4e4e7 !important;
          }
          [data-testid="stTextInput"] input, [data-baseweb="select"] > div {
            background-color: #09090b !important;
            color: #FFFFFF !important;
            border: 1px solid #27272a !important;
            border-radius: 10px !important;
          }
          .stApp code {
            background-color: #18181b !important;
            color: #f4f4f5 !important;
            border: 1px solid #27272a;
            padding: 2px 6px; border-radius: 6px;
          }
          .status-box {
            border-radius: 12px; padding: 15px 18px; margin-bottom: 14px;
            font-size: 0.92rem; line-height: 1.65;
          }
          .status-ok   { background: #09090b; border: 1px solid #27272a; border-left: 3px solid #22c55e; color: #f4f4f5; }
          .status-info { background: #09090b; border: 1px solid #27272a; border-left: 3px solid #FFFFFF; color: #d4d4d8; }
          .status-warn { background: #09090b; border: 1px solid #27272a; border-left: 3px solid #eab308; color: #fde68a; }
          .status-err  { background: #09090b; border: 1px solid #27272a; border-left: 3px solid #ef4444; color: #fca5a5; }
          .status-box ol { margin: 8px 0 0; padding-left: 20px; }
          .circuit-wrap {
            background: #09090b; border: 1px solid #27272a; border-radius: 14px;
            padding: 16px; margin: 12px 0 18px; overflow-x: auto;
          }
          .q-footer {
            margin-top: 32px; padding: 14px 18px; border-top: 1px solid #1f1f22;
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
            color: #71717a; font-size: 0.82rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ============================ QRONOS-INSPIRED HERO CANVAS ============================
hero_bg = "#FFFFFF" if light_mode else "#000000"
hero_bd = "#c7ddf5" if light_mode else "#27272a"
hero_title = "#0f172a" if light_mode else "#FFFFFF"
hero_sub = "#475569" if light_mode else "#a1a1aa"
hero_dot = "#00ABE4" if light_mode else "#ffffff"
hero_pill_bg = "#E9F1FA" if light_mode else "#111113"
hero_pill_txt = "#0077a8" if light_mode else "#e4e4e7"
hero_pill_bd = "#00ABE4" if light_mode else "#27272a"

components.html(
    f"""
    <div style="position:relative; width:100%; height:235px; border-radius:16px; overflow:hidden;
                background:{hero_bg}; border:1px solid {hero_bd}; font-family:Inter,-apple-system,sans-serif;">
      <canvas id="qronosCanvas" style="position:absolute; inset:0; width:100%; height:100%;"></canvas>
      <div style="position:relative; z-index:2; height:100%; display:flex; flex-direction:column;
                  justify-content:space-between; padding:22px 28px; box-sizing:border-box;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span style="font-size:11px; font-weight:700; letter-spacing:0.14em; text-transform:uppercase;
                       padding:4px 12px; border-radius:999px; background:{hero_pill_bg};
                       color:{hero_pill_txt}; border:1px solid {hero_pill_bd};">
            CROWDGUARD · AUTONOMOUS SAFETY ENGINE
          </span>
          <span style="font-size:11px; color:{hero_sub}; letter-spacing:0.06em;">
            ZONE 1 · 1 HZ CLOSED LOOP
          </span>
        </div>
        <div style="max-width:740px;">
          <div style="font-size:28px; font-weight:800; line-height:1.15; letter-spacing:-0.025em; color:{hero_title};">
            Intelligent Crowd Density &amp; Stampede Prediction
          </div>
          <div style="font-size:13.5px; color:{hero_sub}; margin-top:8px; line-height:1.5;">
            Coordinate aerial drone density, ESP32 ground sensors, and Random Forest inference in real time.
          </div>
        </div>
        <div style="overflow:hidden; white-space:nowrap; border-top:1px solid {hero_bd}; padding-top:10px;">
          <div id="marquee" style="display:inline-block; font-size:11px; letter-spacing:0.1em; text-transform:uppercase;
                                   color:{hero_sub}; animation: mq 24s linear infinite;">
            ESP32 DEVKIT · WOKWI SIMULATOR · MQTT HIVEMQ · RANDOM FOREST (89.64% F1) · ISOLATION FOREST · DHT22 · MPU6050 IMU · HC-SR04 GATES · SSD1306 OLED · PYTHON SCIKIT-LEARN · STREAMLIT CLOUD ·&nbsp;
            ESP32 DEVKIT · WOKWI SIMULATOR · MQTT HIVEMQ · RANDOM FOREST (89.64% F1) · ISOLATION FOREST · DHT22 · MPU6050 IMU · HC-SR04 GATES · SSD1306 OLED · PYTHON SCIKIT-LEARN · STREAMLIT CLOUD ·
          </div>
        </div>
      </div>
    </div>
    <style>
      body {{ margin: 0; background: transparent; overflow: hidden; }}
      @keyframes mq {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(-50%); }} }}
    </style>
    <script>
      const canvas = document.getElementById('qronosCanvas');
      const ctx = canvas.getContext('2d');
      let w, h, t = 0;
      function resize() {{
        w = canvas.width = canvas.offsetWidth * (window.devicePixelRatio || 1);
        h = canvas.height = canvas.offsetHeight * (window.devicePixelRatio || 1);
      }}
      resize();
      window.addEventListener('resize', resize);

      const RINGS = 16, PTS = 36;
      function draw() {{
        ctx.clearRect(0, 0, w, h);
        const cx = w * 0.78, cy = h * 0.48;
        const maxR = Math.min(w, h) * 0.72;
        for (let r = 0; r < RINGS; r++) {{
          const p = r / (RINGS - 1);
          const radius = maxR * (0.16 + 0.84 * p);
          const spin = t * (0.45 - p * 0.25) + p * 2.4;
          const alpha = (1 - p * 0.72) * 0.42;
          ctx.strokeStyle = '{hero_dot}';
          ctx.globalAlpha = alpha * 0.35;
          ctx.beginPath();
          for (let i = 0; i <= PTS; i++) {{
            const a = (i / PTS) * Math.PI * 2 + spin;
            const x = cx + Math.cos(a) * radius;
            const y = cy + Math.sin(a) * radius * 0.42 + (p - 0.5) * h * 0.28;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          }}
          ctx.stroke();

          ctx.fillStyle = '{hero_dot}';
          ctx.globalAlpha = alpha;
          for (let i = 0; i < PTS; i += 2) {{
            const a = (i / PTS) * Math.PI * 2 + spin;
            const x = cx + Math.cos(a) * radius;
            const y = cy + Math.sin(a) * radius * 0.42 + (p - 0.5) * h * 0.28;
            ctx.beginPath();
            ctx.arc(x, y, 1.5 * (window.devicePixelRatio || 1), 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
        ctx.globalAlpha = 1;
        t += 0.012;
        requestAnimationFrame(draw);
      }}
      draw();
    </script>
    """,
    height=245,
)

tab_live, tab_results, tab_data, tab_arch, tab_guide = st.tabs(
    ["Live AI Monitor", "AI Results", "Dataset Explorer", "Architecture", "Guide & Help"]
)


def render_monitor_panel(dens, rate, n_db, v_g, t_c, h_pct, h_idx, source_tag, extra_inflow=None, extra_pir=None, history_df=None):
    stress = compute_stress_index(dens, n_db, v_g, h_idx)
    X_live = pd.DataFrame([[dens, rate, n_db, v_g, t_c, h_pct, h_idx, stress]], columns=FEATURES)
    ml_pred = int(model.predict(X_live)[0])
    ml_probs = model.predict_proba(X_live)[0]
    ml_conf = float(ml_probs[ml_pred]) * 100.0

    edge_pred, edge_pts, bd_df = evaluate_edge_rules(dens, rate, n_db, v_g, h_idx)
    final_risk = max(edge_pred, ml_pred)
    color = RISK_COLORS[final_risk]
    risk_anim = " risk-crit" if final_risk == 3 else (" risk-high" if final_risk == 2 else "")

    st.markdown(
        f"""
        <div class="risk-card{risk_anim}" style="border-left: 5px solid {color};">
          <div class="eyebrow">Zone 1 · {source_tag} · Combined Safety Status</div>
          <div class="risk-title" style="color: {color};">{RISK_NAMES[final_risk]}</div>
          <div class="risk-sub">{RISK_ACTIONS[final_risk]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Crowd Density", f"{dens:.2f} p/m²")
    c2.metric("Panic Noise", f"{n_db:.1f} dB")
    c3.metric("Barrier Vibration", f"{v_g:.2f} g")
    c4.metric("Heat Index", f"{h_idx:.1f} °C")
    c5.metric("AI Prediction", RISK_NAMES[ml_pred], f"{ml_conf:.1f}% confidence")

    if extra_inflow is not None:
        g1, g2, g3 = st.columns(3)
        g1.metric("Net Gate Inflow", f"{extra_inflow} people")
        g2.metric("PIR Motion", "ACTIVE" if extra_pir else "Idle")
        g3.metric("Density Surge Rate", f"{rate:.3f} p/m²/s")

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.subheader("Random Forest Class Probabilities")
        prob_df = pd.DataFrame(
            {
                "Risk Level": [RISK_NAMES[i] for i in range(4)],
                "Probability (%)": [round(float(ml_probs[i]) * 100, 1) for i in range(4)],
            }
        )
        fig_prob = px.bar(
            prob_df,
            x="Risk Level",
            y="Probability (%)",
            color="Risk Level",
            color_discrete_map={RISK_NAMES[i]: RISK_COLORS[i] for i in range(4)},
            range_y=[0, 105],
            text="Probability (%)",
        )
        fig_prob.update_layout(template=PLOTLY_TEMPLATE, showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_prob, use_container_width=True)

    with col_right:
        st.subheader(f"Why This Level? (Edge Score: {edge_pts} pts → {RISK_NAMES[edge_pred]})")
        st.dataframe(bd_df, use_container_width=True, hide_index=True)
        st.markdown(
            f"""
            <div class="decision-box">
              <div class="dec-title">Combined Safety Decision:</div>
              <div>ESP32 Edge Rule says <strong>{RISK_NAMES[edge_pred]}</strong></div>
              <div>Random Forest AI says <strong>{RISK_NAMES[ml_pred]} ({ml_conf:.1f}%)</strong></div>
              <div>Final alert uses the stricter level: <strong>{RISK_NAMES[final_risk]}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if history_df is not None and len(history_df) > 1:
        st.subheader("Live Incoming Hardware Telemetry (Last 60 Readings)")
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=history_df["time"], y=history_df["aerial_density"], name="Density (p/m²)", line=dict(color="#2dd4bf", width=2.2)))
        fig_ts.add_trace(go.Scatter(x=history_df["time"], y=history_df["noise_db"], name="Noise (dB)", yaxis="y2", line=dict(color="#eab308", width=1.6)))
        fig_ts.update_layout(
            template=PLOTLY_TEMPLATE,
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="Density (p/m²)", range=[0, 7.5]),
            yaxis2=dict(title="Noise (dB)", overlaying="y", side="right", range=[35, 115]),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.subheader("Recorded Wokwi Telemetry Timeline (All 541 Readings)")
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(y=df["aerial_density"], name="Density (p/m²)", line=dict(color="#2dd4bf", width=2)))
        fig_ts.add_trace(go.Scatter(y=df["noise_db"], name="Noise (dB)", yaxis="y2", line=dict(color="#eab308", width=1.6)))
        fig_ts.update_layout(
            template=PLOTLY_TEMPLATE,
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Recorded Sample Index",
            yaxis=dict(title="Density (p/m²)", range=[0, 7.5]),
            yaxis2=dict(title="Noise (dB)", overlaying="y", side="right", range=[35, 115]),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    return ml_pred


# ============================ TAB 1: LIVE AI MONITOR ============================
with tab_live:
    if mode == "Interactive Simulator (Demo)":
        heat = compute_heat_index(temp, hum)
        render_monitor_panel(density, surge, noise, vib, temp, hum, heat, "Interactive Demo Mode")
    else:
        bridge = get_mqtt_bridge(mqtt_broker.strip(), mqtt_topic.strip())

        @st.fragment(run_every=2)
        def live_mqtt_view():
            snap = bridge.snapshot()
            status_col1, status_col2 = st.columns([3, 1])
            with status_col1:
                if snap["connected"]:
                    st.markdown(
                        f'<div class="status-box status-ok"><span class="live-dot"></span><strong>Connected</strong> to <code>{mqtt_broker}</code> · Listening on <code>{mqtt_topic}</code> · Received <strong>{snap["msg_count"]}</strong> packets</div>',
                        unsafe_allow_html=True,
                    )
                elif snap["error"]:
                    st.markdown(
                        f'<div class="status-box status-err"><strong>MQTT Error:</strong> {snap["error"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="status-box status-warn"><strong>Connecting</strong> to <code>{mqtt_broker}</code>...</div>',
                        unsafe_allow_html=True,
                    )
            with status_col2:
                if st.button("Refresh Now", use_container_width=True):
                    st.rerun()

            if snap["latest"] is None:
                st.markdown(
                    """
                    <div class="status-box status-info">
                      <div><strong>Waiting for your ESP32 hardware or Wokwi simulation to publish data...</strong></div>
                      <ol>
                        <li>Open your Wokwi project (or power on your physical ESP32 running <code>wokwi/sketch.ino</code>).</li>
                        <li>Ensure <code>TOPIC_TELEMETRY</code> matches the topic in the sidebar.</li>
                        <li>Live readings, AI predictions, and charts will appear here automatically every 2 seconds.</li>
                      </ol>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                return

            r = snap["latest"]
            age = snap["age_s"]
            tag = f"Live ESP32 Hardware ({r['time']})" if (age is not None and age < 15) else f"Last Hardware Reading ({r['time']} · {int(age)}s ago)"
            hist_df = pd.DataFrame(snap["history"]) if snap["history"] else None
            pred = render_monitor_panel(
                r["aerial_density"],
                r["density_rate"],
                r["noise_db"],
                r["vib_g"],
                r["temp_c"],
                r["humidity_pct"],
                r["heat_index_c"],
                tag,
                extra_inflow=r["net_inflow"],
                extra_pir=r["pir_motion"],
                history_df=hist_df,
            )
            if send_back_ml and age is not None and age < 10:
                bridge.publish_ml_alert(pred)

        live_mqtt_view()

# ============================ TAB 2: AI RESULTS ============================
with tab_results:
    st.subheader("Supervised ML Model Comparison (Test Set with Realistic Sensor Noise)")
    if RESULTS_CSV.exists():
        res_df = pd.read_csv(RESULTS_CSV)
        best_row = res_df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model", best_row["Model"])
        k2.metric("Best F1-Score", f"{best_row['F1-Score (%)']}%")
        k3.metric("Test Accuracy", f"{best_row['Test Accuracy (%)']}%")
        k4.metric("Fastest Inference", "Decision Tree", "0.0028 ms / sample", delta_color="off")
        st.dataframe(res_df, use_container_width=True, hide_index=True)
    else:
        st.warning("model_comparison_results.csv not found in ml/outputs.")

    st.subheader("Evaluation Plots")
    fig_meta = [
        ("fig1_class_distribution.png", "Fig. 1 · Class Distribution", "Sample count per risk class collected from Wokwi."),
        ("fig2_density_vs_noise.png", "Fig. 2 · Density vs. Panic Noise", "Feature space separation across Safe, Moderate, High, and Critical crowds."),
        ("fig3_model_comparison.png", "Fig. 3 · Model Comparison", "Test Accuracy vs. Weighted F1-Score across all 6 ML classifiers."),
        ("fig4_confusion_matrix.png", "Fig. 4 · Confusion Matrix (Random Forest)", "Diagonal = correct predictions; off-diagonal = misclassifications."),
        ("fig5_feature_importance.png", "Fig. 5 · Feature Importance", "Stress index and aerial crowd density dominate predictions."),
        ("fig6_roc_curves.png", "Fig. 6 · Multi-Class ROC Curves", "Per-class separability (AUC close to 1.0 indicates strong ranking)."),
        ("fig7_isolation_forest_anomalies.png", "Fig. 7 · Isolation Forest Anomaly Scores", "Unsupervised anomaly detector trained only on normal crowd readings."),
    ]
    for i in range(0, len(fig_meta), 2):
        cols = st.columns(2)
        for col, (fname, title, caption) in zip(cols, fig_meta[i : i + 2]):
            fpath = OUTPUTS_DIR / fname
            if fpath.exists():
                with col:
                    st.markdown(f"**{title}**")
                    st.image(str(fpath), use_container_width=True)
                    st.caption(caption)

# ============================ TAB 3: DATASET ============================
with tab_data:
    unique_states = df[["aerial_density", "noise_db", "vib_g", "temp_c"]].round(1).drop_duplicates().shape[0]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Readings", len(df))
    d2.metric("Unique Sensor States", unique_states)
    d3.metric("Features Used", len(FEATURES))
    d4.metric("Risk Classes", 4)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Class Balance")
        counts = df["local_risk"].value_counts().sort_index()
        bal_df = pd.DataFrame({"Risk Level": [RISK_NAMES[i] for i in counts.index], "Rows": counts.values})
        fig_bal = px.bar(
            bal_df,
            x="Risk Level",
            y="Rows",
            color="Risk Level",
            color_discrete_map={RISK_NAMES[i]: RISK_COLORS[i] for i in range(4)},
            text="Rows",
        )
        fig_bal.update_layout(template=PLOTLY_TEMPLATE, showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_bal, use_container_width=True)

    with col_b:
        st.subheader("Sensor Value Ranges")
        range_rows = []
        for col_name, label, unit in [
            ("aerial_density", "Drone Crowd Density", "p/m²"),
            ("noise_db", "Acoustic Panic Noise", "dB"),
            ("vib_g", "Barrier Vibration", "g"),
            ("temp_c_clean", "Temperature (Cleaned)", "°C"),
            ("humidity_pct", "Humidity", "%"),
            ("heat_index_clean", "Heat Index (Cleaned)", "°C"),
        ]:
            range_rows.append(
                {
                    "Sensor": label,
                    "Min": round(float(df[col_name].min()), 2),
                    "Max": round(float(df[col_name].max()), 2),
                    "Unit": unit,
                }
            )
        st.dataframe(pd.DataFrame(range_rows), use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(25), use_container_width=True)
    st.download_button(
        "Download crowd_simulation_data.csv",
        data=CSV_PATH.read_bytes(),
        file_name="crowd_simulation_data.csv",
        mime="text/csv",
    )

# ============================ TAB 4: ARCHITECTURE ============================
with tab_arch:
    st.subheader("Three-Layer System Architecture")
    l1, l2, l3 = st.columns(3)
    with l1:
        st.markdown(
            """
            <div class="arch-card">
              <div class="arch-head arch-h1">01 · Sensing &amp; Embedded (ESP32)</div>
              <ul>
                <li>ESP32 DevKit v1 (Wokwi or real hardware)</li>
                <li>Drone density feed (<code>GPIO 34</code>)</li>
                <li>Panic noise sensor (<code>GPIO 35</code>)</li>
                <li>2x HC-SR04 gate counters</li>
                <li>DHT22, PIR, MPU6050 IMU</li>
                <li>Local OLED, LEDs &amp; Buzzer failsafe</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with l2:
        st.markdown(
            """
            <div class="arch-card">
              <div class="arch-head arch-h2">02 · Processing &amp; AI (Python)</div>
              <ul>
                <li>Outlier cleaning + Stress Index</li>
                <li>Leak-free 75/25 split + sensor noise</li>
                <li>6 classifiers compared (5-fold CV)</li>
                <li>Best: Random Forest (<strong>89.64% F1</strong>)</li>
                <li>Isolation Forest anomaly detector</li>
                <li>Live closed-loop MQTT inference</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with l3:
        st.markdown(
            """
            <div class="arch-card">
              <div class="arch-head arch-h3">03 · Cloud &amp; Visualization</div>
              <ul>
                <li>MQTT pub/sub (<code>broker.hivemq.com</code>)</li>
                <li>Streamlit Cloud live hardware app</li>
                <li>Node.js Gridline local dashboard</li>
                <li>Automatic CSV dataset logging</li>
                <li>Real-time AI alert feedback to ESP32</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("End-to-End Closed-Loop Data Flow")
    gv_fill = "#FFFFFF" if light_mode else "#09090b"
    gv_border = "#00ABE4" if light_mode else "#FFFFFF"
    gv_text = "#0f172a" if light_mode else "#FFFFFF"
    gv_edge = "#0077a8" if light_mode else "#a1a1aa"
    st.graphviz_chart(
        f"""
        digraph {{
          rankdir=LR;
          bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="{gv_fill}", color="{gv_border}", fontcolor="{gv_text}", fontname="Helvetica"];
          edge [color="{gv_edge}", fontcolor="{gv_edge}", fontsize=10];
          S [label="Sensors\\n(Drone + Ground IoT)"];
          E [label="ESP32 Edge MCU\\n(Local Rules + Alarm)"];
          M [label="MQTT Broker\\n(HiveMQ)"];
          AI [label="Streamlit Cloud +\\nRandom Forest AI"];
          S -> E -> M;
          M -> AI [label="telemetry JSON"];
          AI -> M [label="ml_alert (0-3)"];
          M -> E [label="OLED [ML]"];
        }}
        """,
        use_container_width=True,
    )

    st.subheader("ESP32 Circuit Diagram & Pinout")
    if CIRCUIT_IMG.exists():
        st.image(str(CIRCUIT_IMG), use_container_width=True)
    else:
        st.warning("Circuit diagram image not found at docs/esp32_circuit_diagram.png.")

    st.markdown(
        """
        <div class="guide-box">
          <h3>Circuit Explanation</h3>
          <ul>
            <li><strong>ADC1 Analog Inputs (GPIO 34 &amp; 35):</strong> Potentiometers simulating Drone Density and Panic Noise are wired to ADC1 pins because ESP32 disables ADC2 while Wi-Fi is active.</li>
            <li><strong>Shared I2C Bus (GPIO 21 SDA, GPIO 22 SCL):</strong> Both the MPU6050 IMU (<code>0x68</code>) and SSD1306 OLED (<code>0x3C</code>) share two pins without conflict using separate hex addresses.</li>
            <li><strong>Bidirectional Gate Counting (GPIO 18/19 &amp; 16/17):</strong> Two HC-SR04 ultrasonic sensors measure crossings under 80 cm with rising-edge detection to compute net crowd inflow.</li>
            <li><strong>Environment &amp; Motion (GPIO 4 &amp; 27):</strong> DHT22 provides temperature and humidity for Heat Index calculation, while PIR confirms crowd movement in the zone.</li>
            <li><strong>Local Failsafe Actuators (GPIO 25, 26, 33, 32):</strong> Green/Yellow/Red LEDs (each protected by a 220Ω resistor) and the Piezo Buzzer trigger immediately on-device even if Wi-Fi drops.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================ TAB 5: GUIDE & HELP ============================
with tab_guide:
    st.markdown(
        """
        <div class="guide-box">
          <h3>What This System Does</h3>
          <p>
            CrowdGuard combines aerial crowd density (from a drone vision feed) with ground IoT sensors
            (panic acoustics, barrier vibration, heat stress, gate counters, and motion) on an ESP32.
            Every second, it checks both on-device rules and a trained Random Forest model to warn security
            teams before dangerous crowd surges occur.
          </p>
        </div>

        <div class="guide-box">
          <h3>How to Connect Real Physical ESP32 Hardware</h3>
          <ol>
            <li>Flash <code>wokwi/sketch.ino</code> onto a physical <strong>ESP32 DevKit v1</strong> using Arduino IDE.</li>
            <li>Change <code>WIFI_SSID</code> and <code>WIFI_PASSWORD</code> (lines 28–29) to your real Wi-Fi network.</li>
            <li>Wire your sensors to the same GPIOs (use a <code>1kΩ / 2kΩ</code> voltage divider on 5V HC-SR04 <code>ECHO</code> pins).</li>
            <li>In the left sidebar of this website, switch <strong>Data Source → Live Hardware / Wokwi (MQTT)</strong>.</li>
            <li>Live sensor data appears every 2 seconds, and with <strong>Send AI prediction back to ESP32</strong> checked,
                this website sends Random Forest predictions back to your physical ESP32 OLED (<code>[ML]</code>).</li>
          </ol>
        </div>

        <div class="guide-box">
          <h3>Risk Thresholds</h3>
          <ul>
            <li><strong>0 · SAFE (&lt; 2.0 p/m²):</strong> Free movement, balanced entry/exit.</li>
            <li><strong>1 · MODERATE (2.0 – 3.5 p/m²):</strong> Slower flow, congestion forming.</li>
            <li><strong>2 · HIGH (3.5 – 5.0 p/m²):</strong> Bottlenecks, rising noise, heat, and barrier contact.</li>
            <li><strong>3 · CRITICAL (&gt; 5.0 p/m²):</strong> Crowd turbulence and shockwaves — immediate evacuation control.</li>
          </ul>
        </div>

        <div class="guide-box">
          <h3>Current Limitations</h3>
          <ul>
            <li>Training data comes from the Wokwi simulator rather than a live physical crowd or flying drone.</li>
            <li>Supervised labels originate from the ESP32 edge rule-set, so models learn to recover those rules under sensor noise.</li>
            <li>For real deployment, replace the public HiveMQ broker with a private TLS-encrypted MQTT broker.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================ QRONOS STATUS FOOTER ============================
st.markdown(
    """
    <div class="q-footer">
      <span><span class="live-dot"></span>All crowd-safety monitoring systems operational</span>
      <span>CrowdGuard · ESP32 · Drone · MQTT · Random Forest</span>
    </div>
    """,
    unsafe_allow_html=True,
)
