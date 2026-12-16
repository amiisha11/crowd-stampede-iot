"""
Step 4: Machine Learning & Anomaly Detection Pipeline
Intelligent Crowd Density & Stampede Prediction System

Compares 6 supervised ML classifiers + 1 unsupervised anomaly detector (Isolation Forest)
on your collected Wokwi ESP32 simulation dataset, and exports IEEE-ready 300-DPI figures
and comparison tables into ml/outputs/.

Works both locally (python ml/train_and_compare.py) and in Google Colab.
"""

import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.05)

# ======================== CONFIGURATION ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "..", "data", "crowd_simulation_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

RISK_NAMES = {0: "Safe", 1: "Moderate", 2: "High", 3: "Critical"}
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


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    print("\nRaw class distribution:")
    print(df["local_risk"].value_counts().sort_index().rename(index=RISK_NAMES))

    # Clean physically unrealistic simulator spikes (e.g., DHT22 slider pushed > 50 C)
    outliers = (df["temp_c"] > 50.0).sum()
    if outliers > 0:
        print(f"\n[Data Cleaning] Capping {outliers} extreme DHT22 outlier rows (temp_c > 50°C) to realistic outdoor range.")
        df["temp_c"] = df["temp_c"].clip(lower=15.0, upper=45.0)
        # Recompute simplified steady heat index for clipped rows
        df["heat_index_c"] = np.where(
            df["heat_index_c"] > 60.0,
            df["temp_c"] + 0.1 * df["humidity_pct"] - 1.5,
            df["heat_index_c"],
        )

    # Feature engineering: composite physical crowd stress index
    df["stress_index"] = (
        (df["aerial_density"] / 7.0) * 0.45
        + ((df["noise_db"] - 40.0) / 70.0) * 0.25
        + np.clip(df["vib_g"], 0.0, 1.5) / 1.5 * 0.20
        + np.clip((df["heat_index_c"] - 20.0) / 30.0, 0.0, 1.0) * 0.10
    )
    return df


def build_realistic_noise_augmented_set(df: pd.DataFrame, repeats: int = 3, seed: int = 42) -> pd.DataFrame:
    """
    Why this function exists (important IoT ML concept):
    In a simulator like Wokwi, slider values stay constant between clicks, producing
    repeated identical rows. Real sensors always have hardware measurement noise:
      - Drone YOLOv8/CSRNet crowd count jitter: +/- 0.45 people/m^2
      - Acoustic microphone noise:              +/- 4.5 dB
      - MPU6050 accelerometer noise:            +/- 0.10 g
      - DHT22 temperature / humidity tolerance: +/- 1.0 C, +/- 3.0% RH
    Adding realistic Gaussian sensor noise tests whether each ML model generalizes
    to noisy real-world field conditions rather than memorizing fixed slider positions.
    """
    rng = np.random.default_rng(seed)
    frames = [df.copy()]
    for _ in range(repeats):
        noisy = df.copy()
        noisy["aerial_density"] = np.clip(noisy["aerial_density"] + rng.normal(0, 0.45, len(df)), 0.0, 7.5)
        noisy["density_rate"] = noisy["density_rate"] + rng.normal(0, 0.08, len(df))
        noisy["noise_db"] = np.clip(noisy["noise_db"] + rng.normal(0, 4.5, len(df)), 40.0, 115.0)
        noisy["vib_g"] = np.clip(noisy["vib_g"] + rng.normal(0, 0.10, len(df)), 0.0, 2.0)
        noisy["temp_c"] = np.clip(noisy["temp_c"] + rng.normal(0, 1.0, len(df)), 15.0, 45.0)
        noisy["humidity_pct"] = np.clip(noisy["humidity_pct"] + rng.normal(0, 3.0, len(df)), 10.0, 100.0)
        noisy["heat_index_c"] = np.clip(noisy["heat_index_c"] + rng.normal(0, 1.2, len(df)), 15.0, 55.0)
        noisy["stress_index"] = (
            (noisy["aerial_density"] / 7.0) * 0.45
            + ((noisy["noise_db"] - 40.0) / 70.0) * 0.25
            + np.clip(noisy["vib_g"], 0.0, 1.5) / 1.5 * 0.20
            + np.clip((noisy["heat_index_c"] - 20.0) / 30.0, 0.0, 1.0) * 0.10
        )
        frames.append(noisy)
    return pd.concat(frames, ignore_index=True)


def save_eda_plots(df_raw: pd.DataFrame, df_eval: pd.DataFrame):
    # Figure 1: Collected Class Distribution
    counts = df_raw["local_risk"].value_counts().sort_index()
    colors = ["#10b981", "#f59e0b", "#f97316", "#ef4444"]
    plt.figure(figsize=(7, 4.5))
    bars = plt.bar([RISK_NAMES[i] for i in counts.index], counts.values, color=colors[: len(counts)])
    for bar, val in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val), ha="center", fontweight="bold")
    plt.title("Collected Wokwi Simulation Dataset — Class Distribution")
    plt.xlabel("Stampede Risk Level")
    plt.ylabel("Number of Telemetry Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig1_class_distribution.png"), dpi=300)
    plt.close()

    # Figure 2: Crowd Density vs Panic Noise (Noise-Augmented Feature Space)
    plt.figure(figsize=(7.5, 5))
    palette = {0: "#10b981", 1: "#f59e0b", 2: "#f97316", 3: "#ef4444"}
    for risk_id, name in RISK_NAMES.items():
        sub = df_eval[df_eval["local_risk"] == risk_id]
        plt.scatter(sub["aerial_density"], sub["noise_db"], label=name, alpha=0.55, s=28, color=palette[risk_id])
    plt.title("Crowd Density vs. Acoustic Panic Level by Risk Class")
    plt.xlabel("Drone Aerial Density (people / m²)")
    plt.ylabel("Acoustic Panic Noise (dB)")
    plt.legend(title="Risk Class")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig2_density_vs_noise.png"), dpi=300)
    plt.close()


def train_and_compare_models(df_train: pd.DataFrame, df_test: pd.DataFrame):
    # Train/test were split on ORIGINAL readings before noise was added (no leakage)
    X_train, y_train = df_train[FEATURES], df_train["local_risk"].astype(int)
    X_test, y_test = df_test[FEATURES], df_test["local_risk"].astype(int)
    g_train = df_train["orig_id"]

    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "K-Nearest Neighbors": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=7))]),
        "SVM (RBF Kernel)": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True, random_state=42))]),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42),
    }

    results = []
    trained = {}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n================ MODEL COMPARISON RESULTS ================")
    for name, model in models.items():
        cv_acc = cross_val_score(model, X_train, y_train, groups=g_train, cv=cv, scoring="accuracy").mean()

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_ms = ((time.perf_counter() - t1) / len(X_test)) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        results.append({
            "Model": name,
            "CV Accuracy (%)": round(cv_acc * 100, 2),
            "Test Accuracy (%)": round(acc * 100, 2),
            "Precision (%)": round(prec * 100, 2),
            "Recall (%)": round(rec * 100, 2),
            "F1-Score (%)": round(f1 * 100, 2),
            "Train Time (ms)": round(train_ms, 2),
            "Infer / Sample (ms)": round(infer_ms, 4),
        })
        trained[name] = model

    res_df = pd.DataFrame(results).sort_values(by="F1-Score (%)", ascending=False).reset_index(drop=True)
    print(res_df.to_string(index=False))
    res_df.to_csv(os.path.join(OUT_DIR, "model_comparison_results.csv"), index=False)

    # Figure 3: Model Accuracy & F1 Comparison Bar Chart
    plt.figure(figsize=(9, 5))
    x_pos = np.arange(len(res_df))
    w = 0.35
    plt.bar(x_pos - w / 2, res_df["Test Accuracy (%)"], width=w, label="Test Accuracy (%)", color="#38bdf8")
    plt.bar(x_pos + w / 2, res_df["F1-Score (%)"], width=w, label="Weighted F1-Score (%)", color="#10b981")
    plt.xticks(x_pos, res_df["Model"], rotation=20, ha="right")
    plt.ylim(max(0, res_df["F1-Score (%)"].min() - 10), 102)
    plt.ylabel("Score (%)")
    plt.title("Supervised ML Model Comparison on Noisy Crowd IoT Telemetry")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig3_model_comparison.png"), dpi=300)
    plt.close()

    # Best Model Diagnostics
    best_name = res_df.iloc[0]["Model"]
    best_model = trained[best_name]
    y_pred_best = best_model.predict(X_test)

    print(f"\nBest Model: {best_name}")
    print(classification_report(y_test, y_pred_best, target_names=[RISK_NAMES[i] for i in range(4)]))

    # Save best model for Phase 5 live inference
    joblib.dump(best_model, os.path.join(OUT_DIR, "best_stampede_model.pkl"))

    # Figure 4: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_best)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=[RISK_NAMES[i] for i in range(4)],
        yticklabels=[RISK_NAMES[i] for i in range(4)],
    )
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted Risk Class")
    plt.ylabel("Actual Risk Class")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig4_confusion_matrix.png"), dpi=300)
    plt.close()

    # Figure 5: Feature Importance (from Random Forest)
    rf = trained["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
    plt.figure(figsize=(7.5, 4.5))
    imp.plot(kind="barh", color="#6366f1")
    plt.title("Sensor Feature Importance for Stampede Risk Prediction (Random Forest)")
    plt.xlabel("Relative Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig5_feature_importance.png"), dpi=300)
    plt.close()

    # Figure 6: Multi-Class ROC Curves
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    y_score = best_model.predict_proba(X_test)
    plt.figure(figsize=(7, 5.5))
    roc_colors = ["#10b981", "#f59e0b", "#f97316", "#ef4444"]
    for i in range(4):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=roc_colors[i], lw=2, label=f"{RISK_NAMES[i]} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.title(f"Multi-Class ROC Curves — {best_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig6_roc_curves.png"), dpi=300)
    plt.close()

    return res_df, best_name


def run_isolation_forest_anomaly_detection(df_eval: pd.DataFrame):
    """
    Unsupervised Stampede Anomaly Detection (inspired by Alzahrani & Algethami, 2025).
    Trains ONLY on Normal crowd readings (Safe + Moderate) with NO labels,
    then tests whether it catches High/Critical stampede surges as anomalies.
    """
    normal_df = df_eval[df_eval["local_risk"].isin([0, 1])]
    X_normal = normal_df[FEATURES]

    iso = IsolationForest(contamination=0.05, random_state=42)
    iso.fit(X_normal)

    scores = iso.decision_function(df_eval[FEATURES])
    preds = iso.predict(df_eval[FEATURES])  # -1 = Anomaly, 1 = Normal

    actual_danger = df_eval["local_risk"].isin([2, 3]).astype(int)
    pred_anomaly = (preds == -1).astype(int)

    acc = accuracy_score(actual_danger, pred_anomaly)
    rec = recall_score(actual_danger, pred_anomaly)
    prec = precision_score(actual_danger, pred_anomaly, zero_division=0)
    f1 = f1_score(actual_danger, pred_anomaly)

    print("\n======== UNSUPERVISED ISOLATION FOREST ANOMALY DETECTION ========")
    print(f"Trained ONLY on Safe/Moderate rows (no danger labels used).")
    print(f"Anomaly Detection Accuracy:  {acc * 100:.2f}%")
    print(f"Danger Catch Rate (Recall):  {rec * 100:.2f}%")
    print(f"Precision:                   {prec * 100:.2f}%")
    print(f"F1-Score:                    {f1 * 100:.2f}%")

    # Figure 7: Anomaly Score Distribution
    plt.figure(figsize=(7.5, 4.5))
    plt.hist(scores[actual_danger == 0], bins=30, alpha=0.65, label="Normal (Safe/Moderate)", color="#10b981")
    plt.hist(scores[actual_danger == 1], bins=30, alpha=0.65, label="Stampede Risk (High/Critical)", color="#ef4444")
    plt.axvline(0.0, color="black", linestyle="--", label="Anomaly Threshold (0.0)")
    plt.title("Isolation Forest Anomaly Score Distribution (Unsupervised)")
    plt.xlabel("Anomaly Score (Lower = More Abnormal)")
    plt.ylabel("Sample Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig7_isolation_forest_anomalies.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    df_raw = load_and_clean_data(CSV_PATH)
    unique_states = df_raw[["aerial_density", "noise_db", "vib_g", "temp_c"]].round(1).drop_duplicates().shape[0]
    print(f"\nUnique sensor situations recorded: {unique_states} (aim for 50+)")

    # Split FIRST on original readings, THEN add sensor noise to each side separately
    df_raw["orig_id"] = np.arange(len(df_raw))
    train_raw, test_raw = train_test_split(df_raw, test_size=0.25, random_state=42, stratify=df_raw["local_risk"])
    df_train = build_realistic_noise_augmented_set(train_raw, repeats=3, seed=1)
    df_test = build_realistic_noise_augmented_set(test_raw, repeats=3, seed=2)
    df_eval = pd.concat([df_train, df_test], ignore_index=True)
    print(f"Train: {len(df_train)} rows | Test: {len(df_test)} rows (no shared original readings)")
    save_eda_plots(df_raw, df_eval)
    train_and_compare_models(df_train, df_test)
    run_isolation_forest_anomaly_detection(df_eval)
    print(f"\nAll IEEE-ready tables, trained model, and 300-DPI plots saved in: {OUT_DIR}")
