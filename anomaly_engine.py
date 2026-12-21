from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "isolation_forest_model.pkl"
FEATURES = ["cpu", "ram", "disk", "bytes_sent", "bytes_received"]


def train_model(data: pd.DataFrame, contamination: float = 0.05):
    features = data[FEATURES].dropna()
    if len(features) < 10:
        raise ValueError("At least 10 valid monitoring records are required.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100,
    )
    model.fit(scaled)
    joblib.dump(
        {"scaler": scaler, "model": model, "features": FEATURES},
        MODEL_FILE,
    )
    return model, scaler


def load_model():
    if not MODEL_FILE.exists():
        return None
    return joblib.load(MODEL_FILE)


def detect_anomalies(data: pd.DataFrame, contamination: float = 0.05):
    if data.empty:
        return data
    bundle = load_model()
    if bundle is None:
        train_model(data, contamination)
        bundle = load_model()

    features = data[FEATURES].fillna(data[FEATURES].median())
    scaled = bundle["scaler"].transform(features)
    model = bundle["model"]
    result = data.copy()
    result["anomaly"] = model.predict(scaled)
    result["anomaly_score"] = model.decision_function(scaled)
    result["diagnosis"] = result.apply(diagnose, axis=1)
    result["recommendation"] = result["diagnosis"].apply(recommend)
    return result


def diagnose(row):
    cpu = float(row["cpu"])
    ram = float(row["ram"])
    disk = float(row["disk"])

    if not row.get("anomaly", 1) == -1:
        return "Normal System Behaviour"
    if cpu > 50:
        return "High CPU Usage Detected"
    if ram > 75:
        return "High Memory Usage Detected"
    if disk > 80:
        return "Critical Disk Usage Detected"
    return "Unusual System Behaviour"


def recommend(diagnosis: str) -> str:
    recommendations = {
        "High CPU Usage Detected": "Check running processes and close unnecessary applications.",
        "High Memory Usage Detected": "Close memory-intensive applications and monitor for memory leaks.",
        "Critical Disk Usage Detected": "Free disk space and remove temporary or unused files.",
        "Unusual System Behaviour": "Monitor system behaviour and review recent background activity.",
        "Normal System Behaviour": "No action required.",
    }
    return recommendations.get(diagnosis, "Monitor the system.")


def plot_cpu_usage(data: pd.DataFrame, output_file=None):
    """Create the report-style CPU usage trend graph."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    result = data.copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    ax.plot(result.index, result["cpu"], color="#2f80ed", linewidth=0.8)
    ax.set_title("CPU Usage", loc="left", fontsize=11)
    ax.set_xlabel("Record Number", fontsize=8)
    ax.set_ylabel("CPU (%)", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7)
    ax.grid(True, color="#dddddd", linewidth=0.5, alpha=0.8)

    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.text(
        0.5,
        0.02,
        "Figure 5.1: CPU Usage Trend",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")

    return fig


def plot_cpu_anomalies(data: pd.DataFrame, output_file=None):
    """Create the CPU usage and anomaly-detection graph."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    result = data.copy().reset_index(drop=True)
    anomaly_rows = result["anomaly"] == -1 if "anomaly" in result else pd.Series(False, index=result.index)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=120)
    ax.plot(
        result.index,
        result["cpu"],
        color="#1f77b4",
        linewidth=1.2,
        label="CPU Usage",
    )
    ax.scatter(
        result.index[anomaly_rows],
        result.loc[anomaly_rows, "cpu"],
        color="red",
        s=24,
        alpha=0.7,
        label="Anomaly",
        zorder=3,
    )

    ax.set_title("CPU Anomaly Detection")
    ax.set_xlabel("Record Number")
    ax.set_ylabel("CPU (%)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.grid(False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.text(
        0.5,
        0.065,
        "Figure 4.11: CPU Anomaly Detection Graph",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Figure 4.15: Dashboard Showing Detected Anomalies",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")

    return fig


def plot_ram_usage(data: pd.DataFrame, output_file=None):
    """Create the report-style RAM usage trend graph."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    result = data.copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    ax.plot(result.index, result["ram"], color="#2f80ed", linewidth=0.8)
    ax.set_title("RAM Usage", loc="left", fontsize=11)
    ax.set_xlabel("Record Number", fontsize=8)
    ax.set_ylabel("RAM (%)", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7)
    ax.grid(True, color="#dddddd", linewidth=0.5, alpha=0.8)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.text(0.5, 0.02, "Figure 5.2: RAM Usage Trend",
             ha="center", va="bottom", fontsize=11, fontweight="bold")

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
    return fig


def plot_disk_usage(data: pd.DataFrame, output_file=None):
    """Create the report-style disk usage trend graph."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    result = data.copy().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    ax.plot(result.index, result["disk"], color="#2f80ed", linewidth=0.8)
    ax.set_title("Disk Usage", loc="left", fontsize=11)
    ax.set_xlabel("Record Number", fontsize=8)
    ax.set_ylabel("Disk (%)", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=7)
    ax.grid(True, color="#dddddd", linewidth=0.5, alpha=0.8)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.text(0.5, 0.02, "Figure 5.3: Disk Usage Trend",
             ha="center", va="bottom", fontsize=11, fontweight="bold")

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
    return fig


def plot_resource_usage(data: pd.DataFrame, output_file=None):
    """Create separate CPU, RAM, and disk usage graphs."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    result = data.copy().reset_index(drop=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 12), dpi=120)

    for ax, column, title, ylabel in (
        (axes[0], "cpu", "CPU Usage Over Time", "CPU (%)"),
        (axes[1], "ram", "RAM Usage Over Time", "RAM (%)"),
        (axes[2], "disk", "Disk Usage Over Time", "Disk (%)"),
    ):
        ax.plot(result.index, result[column], color="#1f77b4", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Record Number")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(False)

    fig.tight_layout()

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")

    return fig


def plot_correlation_matrix(data: pd.DataFrame, output_file=None):
    """Create a correlation heatmap for the system metrics."""
    if data.empty:
        raise ValueError("Cannot plot an empty monitoring dataset.")

    columns = ["cpu", "ram", "disk", "bytes_sent", "bytes_received"]
    available_columns = [column for column in columns if column in data]
    correlation = data[available_columns].corr()

    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(available_columns)), labels=available_columns)
    ax.set_yticks(range(len(available_columns)), labels=available_columns)
    ax.set_title("Correlation Matrix")

    for row in range(len(available_columns)):
        for column in range(len(available_columns)):
            value = correlation.iloc[row, column]
            text_color = "white" if abs(value) >= 0.6 else "black"
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color=text_color, fontsize=8)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlim(-0.5, len(available_columns) - 0.5)
    ax.set_ylim(len(available_columns) - 0.5, -0.5)
    fig.tight_layout()

    if output_file is not None:
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_file, dpi=150, bbox_inches="tight")

    return fig
