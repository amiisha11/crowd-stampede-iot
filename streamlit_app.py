"""
CrowdGuard — Intelligent Crowd Density & Stampede Prediction Command Center
Streamlit Cloud deployment entry point (streamlit_app.py)

Features:
- Live Interactive Stampede Predictor (runs your real trained Random Forest + Edge Rules side-by-side)
- Recorded Wokwi Telemetry Explorer (541 rows, interactive Plotly charts)
- AI Model Comparison & 7 IEEE Result Figures
- System Architecture & Flowcharts
- Complete Beginner-Friendly Guide
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

# ============================ PAGE CONFIG ============================
st.set_page_config(
    page_title="CrowdGuard · Stampede Prediction Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "crowd_simulation_data.csv"
OUTPUTS_DIR = BASE_DIR / "ml" / "outputs"
MODEL_PATH = OUTPUTS_DIR / "best_stampede_model.pkl"
RESULTS_CSV = OUTPUTS_DIR / "model_comparison_results.csv"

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

# Subtle Gridline dark styling touches
st.markdown(
    """
    <style>
      .risk-card {
        padding: 18px 22px; border-radius: 12px;
        border: 1px solid #24262b; background: #111214;
        margin-bottom: 16px;
      }
      .risk-title { font-size: 1.75rem; font-weight: 800; margin: 4px 0; }
      .risk-sub { color: #a0a5ae; font-size: 0.95rem; }
      .eyebrow { color: #6d727b; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }
    </style>
    """,
    unsafe_allow_html=True,
)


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
    # Try loading the saved Colab model first; if scikit-learn version differs, retrain cleanly in <0.5s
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


df = load_dataset()
model, model_status = load_or_train_model(df)

# ============================ SIDEBAR CONTROLS ============================
with st.sidebar:
    st.markdown("## 🛡️ CrowdGuard")
    st.caption("Zone 1 · Main Gate · ESP32 + Drone + ML")
    st.divider()

    st.markdown("### Interactive Sensor Simulator")
    st.caption("Drag sliders to test your trained Random Forest AI live:")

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

    heat = compute_heat_index(temp, hum)
    stress = compute_stress_index(density, noise, vib, heat)

    st.divider()
    st.caption(f"Model: {model_status}")
    st.caption("Tip: Use ⋮ Menu → Settings → Theme to switch Dark / Light mode.")

# ============================ HEADER & TABS ============================
st.title("Intelligent Crowd Density & Stampede Prediction")
st.caption("Autonomous Drones (Simulated) · ESP32 IoT (Wokwi) · MQTT · Machine Learning Command Center")

tab_live, tab_results, tab_data, tab_arch, tab_guide = st.tabs(
    ["📡 Live AI Monitor", "🤖 AI Results", "📊 Dataset Explorer", "🧭 Architecture", "❓ Guide & Help"]
)

# ============================ TAB 1: LIVE AI MONITOR ============================
with tab_live:
    X_live = pd.DataFrame(
        [[density, surge, noise, vib, temp, hum, heat, stress]],
        columns=FEATURES,
    )
    ml_pred = int(model.predict(X_live)[0])
    ml_probs = model.predict_proba(X_live)[0]
    ml_conf = float(ml_probs[ml_pred]) * 100.0

    edge_pred, edge_pts, bd_df = evaluate_edge_rules(density, surge, noise, vib, heat)
    final_risk = max(edge_pred, ml_pred)  # Defense-in-depth safety rule
    color = RISK_COLORS[final_risk]

    st.markdown(
        f"""
        <div class="risk-card" style="border-left: 5px solid {color};">
          <div class="eyebrow">Zone 1 · Combined Safety Status (max of Edge Rule & Random Forest AI)</div>
          <div class="risk-title" style="color: {color};">{RISK_NAMES[final_risk]}</div>
          <div class="risk-sub">{RISK_ACTIONS[final_risk]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Crowd Density", f"{density:.2f} p/m²")
    c2.metric("Panic Noise", f"{noise:.1f} dB")
    c3.metric("Barrier Vibration", f"{vib:.2f} g")
    c4.metric("Heat Index", f"{heat:.1f} °C")
    c5.metric("AI Prediction", RISK_NAMES[ml_pred], f"{ml_conf:.1f}% confidence")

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
        fig_prob.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_prob, use_container_width=True)

    with col_right:
        st.subheader(f"Why This Level? (Edge Score: {edge_pts} pts → {RISK_NAMES[edge_pred]})")
        st.dataframe(bd_df, use_container_width=True, hide_index=True)
        st.info(
            f"**Defense-in-Depth Rule:** ESP32 Edge Rule says **{RISK_NAMES[edge_pred]}**, "
            f"Random Forest AI says **{RISK_NAMES[ml_pred]}** ({ml_conf:.1f}%). "
            f"Final alert uses the stricter level: **{RISK_NAMES[final_risk]}**."
        )

    st.subheader("Recorded Wokwi Telemetry Timeline (All 541 Readings)")
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(y=df["aerial_density"], name="Density (p/m²)", line=dict(color="#2dd4bf", width=2)))
    fig_ts.add_trace(
        go.Scatter(y=df["noise_db"], name="Noise (dB)", yaxis="y2", line=dict(color="#eab308", width=1.6))
    )
    fig_ts.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Recorded Sample Index",
        yaxis=dict(title="Density (p/m²)", range=[0, 7.5]),
        yaxis2=dict(title="Noise (dB)", overlaying="y", side="right", range=[35, 115]),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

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
        k4.metric("Fastest Inference", "Decision Tree (0.0028 ms)")
        st.dataframe(res_df, use_container_width=True, hide_index=True)
    else:
        st.warning("model_comparison_results.csv not found in ml/outputs.")

    st.subheader("IEEE Result Figures (300 DPI)")
    fig_meta = [
        ("fig1_class_distribution.png", "Fig. 1 · Class Distribution", "Sample count per risk class collected from Wokwi."),
        ("fig2_density_vs_noise.png", "Fig. 2 · Density vs. Panic Noise", "Feature space separation across Safe, Moderate, High, and Critical crowds."),
        ("fig3_model_comparison.png", "Fig. 3 · Model Comparison", "Test Accuracy vs. Weighted F1-Score across all 6 ML classifiers."),
        ("fig4_confusion_matrix.png", "Fig. 4 · Confusion Matrix (Random Forest)", "Diagonal = correct predictions; off-diagonal = misclassifications."),
        ("fig5_feature_importance.png", "Fig. 5 · Feature Importance", "Stress index and aerial crowd density dominate predictions."),
        ("fig6_roc_curves.png", "Fig. 6 · Multi-Class ROC Curves", "Per-class separability (AUC close to 1.0 indicates strong ranking)."),
        ("fig7_isolation_forest_anomalies.png", "Fig. 7 · Isolation Forest Anomaly Scores", "Unsupervised detector trained only on normal crowds (inspired by Alzahrani & Algethami, 2025)."),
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
        bal_df = pd.DataFrame(
            {"Risk Level": [RISK_NAMES[i] for i in counts.index], "Rows": counts.values}
        )
        fig_bal = px.bar(
            bal_df,
            x="Risk Level",
            y="Rows",
            color="Risk Level",
            color_discrete_map={RISK_NAMES[i]: RISK_COLORS[i] for i in range(4)},
            text="Rows",
        )
        fig_bal.update_layout(showlegend=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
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
        "⬇ Download crowd_simulation_data.csv",
        data=CSV_PATH.read_bytes(),
        file_name="crowd_simulation_data.csv",
        mime="text/csv",
    )

# ============================ TAB 4: ARCHITECTURE ============================
with tab_arch:
    st.subheader("Three-Layer System Architecture")
    l1, l2, l3 = st.columns(3)
    with l1:
        st.success("**01 · Sensing & Embedded (Wokwi ESP32)**")
        st.markdown(
            "- ESP32 DevKit v1 (Arduino C++)\n"
            "- Drone density feed (`GPIO 34`)\n"
            "- Panic noise sensor (`GPIO 35`)\n"
            "- 2× HC-SR04 gate counters\n"
            "- DHT22, PIR, MPU6050 IMU\n"
            "- Local OLED, LEDs & Buzzer failsafe"
        )
    with l2:
        st.info("**02 · Processing & AI (Python / Colab)**")
        st.markdown(
            "- Outlier cleaning + Stress Index\n"
            "- Leak-free 75/25 split + sensor noise\n"
            "- 6 classifiers compared (5-fold CV)\n"
            "- Best: Random Forest (**89.64% F1**)\n"
            "- Isolation Forest anomaly detector\n"
            "- Closed-loop live MQTT inference"
        )
    with l3:
        st.warning("**03 · Cloud & Visualization**")
        st.markdown(
            "- MQTT pub/sub (`broker.hivemq.com`)\n"
            "- Node.js live dashboard (`dashboard/`)\n"
            "- Streamlit Cloud public app\n"
            "- Automatic CSV dataset logging\n"
            "- Live AI vs. Edge agreement & latency"
        )

    st.subheader("End-to-End Data Flow (Every 1 Second)")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR;
          bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="#16171a", color="#2dd4bf", fontcolor="#ececee", fontname="Helvetica"];
          edge [color="#8a8f98", fontcolor="#a0a5ae", fontsize=10];
          S [label="Virtual Sensors\\n(Drone + IoT)"];
          E [label="ESP32 Edge MCU\\n(Local Rules + Alarm)"];
          M [label="MQTT Broker\\n(HiveMQ)"];
          AI [label="Random Forest AI\\n(Python)"];
          D [label="Command Center\\n+ CSV Dataset"];
          S -> E -> M;
          M -> D;
          M -> AI [label="telemetry"];
          AI -> M [label="ml_alert (0-3)"];
          M -> E [label="OLED [ML]"];
        }
        """,
        use_container_width=True,
    )

# ============================ TAB 5: GUIDE & HELP ============================
with tab_guide:
    st.subheader("What This Project Does")
    st.write(
        "CrowdGuard combines simulated aerial drone crowd density with low-cost ground IoT sensors "
        "(panic acoustics, barrier vibration, heat stress, gate counters, and motion) on an ESP32. "
        "Every second it classifies crowd safety into **Safe**, **Moderate**, **High**, or **Critical** "
        "to warn security teams before a stampede can occur."
    )
    st.subheader("Risk Thresholds (Based on Crowd-Safety Literature)")
    st.markdown(
        "- **0 · SAFE (`< 2.0 p/m²`):** Free movement, balanced entry/exit.\n"
        "- **1 · MODERATE (`2.0 – 3.5 p/m²`):** Slower flow, congestion forming.\n"
        "- **2 · HIGH (`3.5 – 5.0 p/m²`):** Bottlenecks, rising noise, heat, and barrier contact.\n"
        "- **3 · CRITICAL (`> 5.0 p/m²`):** Crowd turbulence and shockwaves — immediate evacuation control."
    )
    st.subheader("Honest Limitations (For Academic Discussion)")
    st.markdown(
        "- All sensor readings come from the Wokwi simulator rather than a live physical crowd or flying drone.\n"
        "- Supervised labels originate from the ESP32 edge rule-set, so models learn to recover those rules under hardware sensor noise.\n"
        "- Physical deployment requires replacing virtual sliders with a real drone vision pipeline (e.g., YOLOv8/CSRNet) and analog microphone/IMU hardware."
    )
