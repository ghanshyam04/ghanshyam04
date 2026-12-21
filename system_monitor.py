import psutil
from datetime import datetime
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "system_metrics.csv"

COLUMNS = [
    "timestamp",
    "cpu",
    "ram",
    "disk",
    "bytes_sent",
    "bytes_received",
]


def collect_metrics(cpu_interval: float = 0.1) -> dict:
    network = psutil.net_io_counters()
    disk_path = Path.home().anchor or "/"
    return {
        "timestamp": datetime.now(),
        "cpu": round(float(psutil.cpu_percent(interval=cpu_interval)), 2),
        "ram": round(float(psutil.virtual_memory().percent), 2),
        "disk": round(float(psutil.disk_usage(str(disk_path)).percent), 2),
        "bytes_sent": int(network.bytes_sent),
        "bytes_received": int(network.bytes_recv),
    }


def append_metric(metric: dict, data_file: Path = DATA_FILE) -> pd.DataFrame:
    row = pd.DataFrame([[metric[column] for column in COLUMNS]], columns=COLUMNS)
    data_file.parent.mkdir(parents=True, exist_ok=True)
    row.to_csv(
        data_file,
        mode="a",
        header=not data_file.exists() or data_file.stat().st_size == 0,
        index=False,
    )
    return row


def load_metrics(data_file: Path = DATA_FILE) -> pd.DataFrame:
    if not data_file.exists():
        return pd.DataFrame(columns=COLUMNS)
    data = pd.read_csv(data_file)
    if data.empty:
        return pd.DataFrame(columns=COLUMNS)
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    numeric_columns = ["cpu", "ram", "disk", "bytes_sent", "bytes_received"]
    data[numeric_columns] = data[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    data = data.dropna(subset=["timestamp"] + numeric_columns)
    return data
