import sqlite3
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATABASE_FILE = BASE_DIR / "system_health.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_FILE)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS system_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cpu REAL NOT NULL,
            ram REAL NOT NULL,
            disk REAL NOT NULL,
            bytes_sent INTEGER NOT NULL,
            bytes_received INTEGER NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cpu REAL NOT NULL,
            ram REAL NOT NULL,
            disk REAL NOT NULL,
            diagnosis TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            anomaly_score REAL NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def insert_metrics(data: pd.DataFrame):
    if data.empty:
        return
    connection = get_connection()
    rows = data[
        ["timestamp", "cpu", "ram", "disk", "bytes_sent", "bytes_received"]
    ].copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"]).astype(str)
    rows.to_sql("system_metrics", connection, if_exists="append", index=False)
    connection.close()


def insert_anomalies(data: pd.DataFrame):
    anomalies = data[data["anomaly"] == -1]
    if anomalies.empty:
        return
    connection = get_connection()
    rows = anomalies[
        ["timestamp", "cpu", "ram", "disk", "diagnosis", "recommendation", "anomaly_score"]
    ].copy()
    rows["timestamp"] = pd.to_datetime(rows["timestamp"]).astype(str)
    rows.to_sql("anomalies", connection, if_exists="append", index=False)
    connection.close()


def load_metrics(limit: int = 5000) -> pd.DataFrame:
    connection = get_connection()
    data = pd.read_sql_query(
        "SELECT timestamp, cpu, ram, disk, bytes_sent, bytes_received "
        "FROM system_metrics ORDER BY id DESC LIMIT ?",
        connection,
        params=(limit,),
    )
    connection.close()
    if data.empty:
        return data
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    return data.sort_values("timestamp").reset_index(drop=True)
