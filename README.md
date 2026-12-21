# AI-Based Real-Time System Health Monitoring and Diagnosis Assistant

This project collects CPU, RAM, disk, and network metrics from the local system, stores
them in CSV/SQLite, detects anomalies with Isolation Forest, diagnoses likely issues,
and displays results in a Streamlit dashboard.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Start continuous monitoring in one terminal:

```powershell
python monitor.py --interval 5
```

Start the dashboard in another terminal:

```powershell
streamlit run app.py
```

Train the model directly:

```powershell
python train_model.py
```

Collect a finite real-monitoring dataset:

```powershell
python monitor.py --interval 0.05 --count 2175
python train_model.py
```

This also creates `cpu_anomaly_detection.png`, containing the CPU usage line and red
markers for records identified as anomalies.
It also creates `system_resource_usage.png`, containing separate CPU, RAM, and disk
usage graphs.
It also creates `correlation_matrix.png`, showing correlations between system metrics.
It also creates `cpu_usage_trend.png`, containing the CPU usage trend and Figure 5.1 caption.

## Optional email alerts

Set these environment variables before starting the dashboard:

```text
SMTP_HOST
SMTP_PORT
SMTP_USER
SMTP_PASSWORD
ALERT_EMAIL
```

## Deploy with Streamlit Community Cloud

1. Create a GitHub repository and upload this project folder.
2. Ensure `app.py`, `requirements.txt`, `system_metrics.csv`, and
   `isolation_forest_model.pkl` are included.
3. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in.
4. Click **Create app**.
5. Select the GitHub repository and branch.
6. Set the main file path to `app.py`.
7. Click **Deploy**.

When deployed, the application displays the committed monitoring dataset and model.
Its data collection service is not the user's local machine because cloud hosting runs
the application on a remote server. For live monitoring of the local Windows computer,
keep `monitor.py` running locally and use an external database or API accessible from
both the local machine and the deployed dashboard.

For optional email alerts, add these values under Streamlit Community Cloud
**App settings → Secrets**:

```toml
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = "587"
SMTP_USER = "your-email@gmail.com"
SMTP_PASSWORD = "your-app-password"
ALERT_EMAIL = "recipient@example.com"
```

## Project structure

- `system_monitor.py`: metrics collection and CSV storage
- `monitor.py`: continuous monitoring service
- `anomaly_engine.py`: Isolation Forest, diagnosis and recommendations
- `database.py`: SQLite storage
- `alert_service.py`: optional SMTP email alerts
- `app.py`: Streamlit dashboard
- `system_metrics.csv`: monitoring dataset
