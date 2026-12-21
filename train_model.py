from anomaly_engine import (
    detect_anomalies,
    plot_correlation_matrix,
    plot_cpu_usage,
    plot_cpu_anomalies,
    plot_ram_usage,
    plot_disk_usage,
    plot_resource_usage,
    train_model,
)
from system_monitor import load_metrics
from pathlib import Path


if __name__ == "__main__":
    data = load_metrics()
    if len(data) < 10:
        raise SystemExit("At least 10 monitoring records are required.")
    model, scaler = train_model(data)
    analysis = detect_anomalies(data)
    base_dir = Path(__file__).resolve().parent
    cpu_usage_output_file = base_dir / "cpu_usage_trend.png"
    ram_usage_output_file = base_dir / "ram_usage_trend.png"
    disk_usage_output_file = base_dir / "disk_usage_trend.png"
    output_file = base_dir / "cpu_anomaly_detection.png"
    resource_output_file = base_dir / "system_resource_usage.png"
    correlation_output_file = base_dir / "correlation_matrix.png"
    cpu_usage_fig = plot_cpu_usage(analysis, cpu_usage_output_file)
    ram_usage_fig = plot_ram_usage(analysis, ram_usage_output_file)
    disk_usage_fig = plot_disk_usage(analysis, disk_usage_output_file)
    fig = plot_cpu_anomalies(analysis, output_file)
    resource_fig = plot_resource_usage(analysis, resource_output_file)
    correlation_fig = plot_correlation_matrix(analysis, correlation_output_file)
    import matplotlib.pyplot as plt
    plt.close(cpu_usage_fig)
    plt.close(ram_usage_fig)
    plt.close(disk_usage_fig)
    plt.close(fig)
    plt.close(resource_fig)
    plt.close(correlation_fig)
    print(f"Training complete. Records: {len(data)}")
    print(f"Anomalies detected: {int((analysis['anomaly'] == -1).sum())}")
    print(f"CPU usage trend saved to: {cpu_usage_output_file}")
    print(f"RAM usage trend saved to: {ram_usage_output_file}")
    print(f"Disk usage trend saved to: {disk_usage_output_file}")
    print(f"CPU anomaly graph saved to: {output_file}")
    print(f"System resource graph saved to: {resource_output_file}")
    print(f"Correlation matrix saved to: {correlation_output_file}")
