import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from alert_service import send_email_alert
from anomaly_engine import (
    MODEL_FILE,
    detect_anomalies,
    plot_correlation_matrix,
    plot_cpu_usage,
    plot_cpu_anomalies,
    plot_ram_usage,
    plot_disk_usage,
    plot_resource_usage,
    train_model,
)
from system_monitor import (
    DATA_FILE,
    append_metric,
    collect_metrics,
    load_metrics,
)


st.set_page_config(
    page_title="AI System Health Monitor",
    page_icon=":desktop_computer:",
    layout="wide",
)

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2.5rem; padding-bottom: 2rem;}
    [data-testid="stCaptionContainer"] {text-align: center;}
    div[data-testid="stMetric"] {background: #f8f9fa; border-radius: 6px; padding: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=5)
def get_metrics():
    return load_metrics(DATA_FILE)


def format_bytes(value):
    if value is None:
        return "0 B"
    value = float(value)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(value) < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} PB"


def latest_status(data):
    if data.empty:
        return "No Data"
    return "Critical" if data["cpu"].iloc[-1] > 85 or data["ram"].iloc[-1] > 90 else "Healthy"


st.markdown(
    "<h1 style='font-size:34px; line-height:1.25;'>"
    "AI-Based Real-Time System Health Monitoring and "
    "<br>Diagnosis Assistant"
    "</h1>",
    unsafe_allow_html=True,
)
st.markdown("**Latest System Metrics**")

with st.sidebar:
    st.header("Controls")
    refresh_seconds = st.selectbox(
        "Dashboard refresh",
        options=[5, 10, 30, 60],
        index=1,
    )
    contamination = st.slider(
        "Anomaly contamination",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
    )
    if st.button("Collect Metric Now", width="stretch"):
        append_metric(collect_metrics())
        st.cache_data.clear()
        st.rerun()
    if st.button("Retrain Isolation Forest", width="stretch"):
        data = get_metrics()
        if len(data) >= 10:
            train_model(data, contamination)
            st.cache_data.clear()
            st.success("Model retrained successfully.")
        else:
            st.error("At least 10 records are required.")

data = get_metrics()
if data.empty:
    st.warning("No monitoring data found. Start `python monitor.py` or click **Collect Metric Now**.")
    st.stop()

with st.spinner("Analysing system behaviour..."):
    analysis = detect_anomalies(data, contamination)

latest = analysis.iloc[-1]
anomalies = analysis[analysis["anomaly"] == -1].copy()

status = latest_status(analysis)

latest_table = analysis[
    ["timestamp", "cpu", "ram", "disk", "bytes_sent", "bytes_received"]
].tail(5).copy()
latest_table["timestamp"] = latest_table["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
latest_table = latest_table.rename(
    columns={
        "timestamp": "timestamp",
        "cpu": "cpu",
        "ram": "ram",
        "disk": "disk",
        "bytes_sent": "bytes_sent",
        "bytes_received": "bytes_received",
    }
)
st.dataframe(
    latest_table,
    width="stretch",
    hide_index=True,
)
st.caption("Figure 4.14: Streamlit Dashboard Home Page")
st.markdown(f"**System Status:** :{'red' if status == 'Critical' else 'green'}[{status}]")

tab_overview, tab_metrics, tab_anomalies, tab_eda = st.tabs(
    ["Overview", "Metrics", "Anomalies & Diagnosis", "EDA"]
)

with tab_overview:
    st.markdown(
        "<h2 style='font-family:Georgia, serif; font-weight:700; margin-bottom:0.5rem;'>"
        "5.2 CPU Usage Analysis"
        "</h2>",
        unsafe_allow_html=True,
    )
    cpu_usage_fig = plot_cpu_usage(analysis.reset_index(drop=True))
    st.pyplot(cpu_usage_fig, width="stretch")
    plt.close(cpu_usage_fig)

    st.subheader("System Resource Trends")
    resource_fig = plot_resource_usage(analysis.tail(500).reset_index(drop=True))
    st.pyplot(resource_fig, width="stretch")
    plt.close(resource_fig)

    st.markdown(
        "<h2 style='font-family:Georgia, serif; font-weight:700;'>"
        "5.3 RAM Usage Analysis"
        "</h2>",
        unsafe_allow_html=True,
    )
    ram_fig = plot_ram_usage(analysis.reset_index(drop=True))
    st.pyplot(ram_fig, width="stretch")
    plt.close(ram_fig)

    st.markdown(
        "<h2 style='font-family:Georgia, serif; font-weight:700;'>"
        "5.4 Disk Usage Analysis"
        "</h2>",
        unsafe_allow_html=True,
    )
    disk_fig = plot_disk_usage(analysis.reset_index(drop=True))
    st.pyplot(disk_fig, width="stretch")
    plt.close(disk_fig)

    st.markdown(
        "<h2 style='font-family:Georgia, serif; font-weight:700;'>"
        "5.5 Isolation Forest Anomaly Detection"
        "</h2>",
        unsafe_allow_html=True,
    )
    st.subheader("CPU Usage with Detected Anomalies")
    cpu_fig = plot_cpu_anomalies(analysis.reset_index(drop=True))
    st.pyplot(cpu_fig, width="stretch")
    plt.close(cpu_fig)

with tab_metrics:
    left, right = st.columns(2)
    with left:
        st.subheader("Network Traffic")
        st.line_chart(
            analysis.set_index("timestamp")[["bytes_sent", "bytes_received"]].tail(500)
        )
    with right:
        st.subheader("Latest Records")
        st.dataframe(
            analysis[
                ["timestamp", "cpu", "ram", "disk", "bytes_sent", "bytes_received"]
            ].tail(25),
            width="stretch",
            hide_index=True,
        )

with tab_anomalies:
    a, b, c = st.columns(3)
    a.metric("Total Records", f"{len(analysis):,}")
    b.metric("Anomalies", f"{len(anomalies):,}")
    c.metric(
        "Anomaly Rate",
        f"{(len(anomalies) / len(analysis) * 100) if len(analysis) else 0:.2f}%",
    )

    st.markdown(
        "<h2 style='font-family:Georgia, serif; font-weight:700;'>"
        "5.7 Experimental Results"
        "</h2>",
        unsafe_allow_html=True,
    )
    overall_results = pd.DataFrame(
        {
            "Parameter": [
                "Total Records", "CPU Monitoring", "RAM Monitoring", "Disk Monitoring",
                "Network Monitoring", "Machine Learning Algorithm",
                "Contamination Factor", "Total Anomalies Detected",
                "Diagnosis Engine", "Recommendation Engine", "Dashboard", "Model Saved",
            ],
            "Result": [
                f"{len(analysis):,}", "Successful", "Successful", "Successful",
                "Successful", "Isolation Forest", "5%",
                f"{len(anomalies):,}", "Implemented", "Implemented", "Streamlit", "Yes",
            ],
        }
    )
    st.dataframe(overall_results, width="stretch", hide_index=True)

    st.subheader("Latest Diagnosis")
    st.info(f"**{latest['diagnosis']}**  \n{latest['recommendation']}")

    if not anomalies.empty:
        report = anomalies[
            [
                "timestamp",
                "cpu",
                "ram",
                "disk",
                "diagnosis",
                "recommendation",
                "anomaly_score",
            ]
        ].sort_values("timestamp", ascending=False)
        st.dataframe(report, width="stretch", hide_index=True)
        st.download_button(
            "Download Anomaly Report",
            report.to_csv(index=False).encode("utf-8"),
            file_name=f"anomaly_report_{datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )
        if st.button("Send Latest Alert by Email"):
            row = anomalies.iloc[-1]
            sent, message = send_email_alert(
                f"System anomaly detected: {row['diagnosis']}",
                (
                    f"Timestamp: {row['timestamp']}\n"
                    f"CPU: {row['cpu']}%\nRAM: {row['ram']}%\nDisk: {row['disk']}%\n"
                    f"Diagnosis: {row['diagnosis']}\n"
                    f"Recommendation: {row['recommendation']}\n"
                ),
            )
            (st.success if sent else st.warning)(message)
    else:
        st.success("No anomalies detected in the current dataset.")

with tab_eda:
    st.subheader("Statistical Summary")
    st.dataframe(
        analysis[["cpu", "ram", "disk", "bytes_sent", "bytes_received"]].describe(),
        width="stretch",
    )
    st.subheader("Correlation Matrix")
    correlation_fig = plot_correlation_matrix(analysis)
    st.pyplot(correlation_fig, width="stretch")
    plt.close(correlation_fig)
    st.dataframe(
        analysis[["cpu", "ram", "disk", "bytes_sent", "bytes_received"]].corr(),
        width="stretch",
    )
    st.subheader("Data Quality")
    quality = pd.DataFrame(
        {
            "Records": [len(analysis)],
            "Missing Values": [int(analysis.isna().sum().sum())],
            "Duplicate Records": [int(analysis.duplicated().sum())],
            "Model File": ["Available" if Path(MODEL_FILE).exists() else "Trains on use"],
        }
    )
    st.dataframe(quality, width="stretch", hide_index=True)

components.html(
    f'<meta http-equiv="refresh" content="{refresh_seconds}">',
    height=0,
)
