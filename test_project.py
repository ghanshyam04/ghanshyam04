import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from anomaly_engine import (
    diagnose,
    plot_correlation_matrix,
    plot_cpu_usage,
    plot_cpu_anomalies,
    plot_ram_usage,
    plot_disk_usage,
    plot_resource_usage,
    recommend,
)
from system_monitor import append_metric, collect_metrics, load_metrics


class ProjectTests(unittest.TestCase):
    def test_collect_metrics_shape(self):
        metric = collect_metrics()
        self.assertEqual(
            set(metric),
            {"timestamp", "cpu", "ram", "disk", "bytes_sent", "bytes_received"},
        )
        self.assertGreaterEqual(metric["cpu"], 0)
        self.assertLessEqual(metric["cpu"], 100)

    def test_append_and_load_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            append_metric(
                {
                    "timestamp": pd.Timestamp("2026-01-01"),
                    "cpu": 20,
                    "ram": 40,
                    "disk": 60,
                    "bytes_sent": 100,
                    "bytes_received": 200,
                },
                path,
            )
            data = load_metrics(path)
            self.assertEqual(len(data), 1)
            self.assertEqual(data.iloc[0]["cpu"], 20)

    def test_diagnosis_rules(self):
        normal = pd.Series({"cpu": 20, "ram": 40, "disk": 50, "anomaly": 1})
        cpu = pd.Series({"cpu": 60, "ram": 40, "disk": 50, "anomaly": -1})
        ram = pd.Series({"cpu": 20, "ram": 80, "disk": 50, "anomaly": -1})
        disk = pd.Series({"cpu": 20, "ram": 40, "disk": 85, "anomaly": -1})
        self.assertEqual(diagnose(normal), "Normal System Behaviour")
        self.assertEqual(diagnose(cpu), "High CPU Usage Detected")
        self.assertEqual(diagnose(ram), "High Memory Usage Detected")
        self.assertEqual(diagnose(disk), "Critical Disk Usage Detected")

    def test_recommendation(self):
        recommendation = recommend("High CPU Usage Detected")
        self.assertIn("process", recommendation.lower())

    def test_cpu_usage_plot(self):
        data = pd.DataFrame({"cpu": [20, 25, 30, 22]})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cpu_usage_trend.png"
            figure = plot_cpu_usage(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)

    def test_ram_usage_plot(self):
        data = pd.DataFrame({"ram": [64, 65, 66, 67]})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ram_usage_trend.png"
            figure = plot_ram_usage(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)

    def test_disk_usage_plot(self):
        data = pd.DataFrame({"disk": [50, 50, 51, 51]})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "disk_usage_trend.png"
            figure = plot_disk_usage(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)

    def test_cpu_anomaly_plot(self):
        data = pd.DataFrame(
            {
                "cpu": [20, 25, 90, 22],
                "anomaly": [1, 1, -1, 1],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cpu_anomaly.png"
            figure = plot_cpu_anomalies(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)

    def test_resource_usage_plot(self):
        data = pd.DataFrame(
            {
                "cpu": [20, 25, 30],
                "ram": [60, 65, 70],
                "disk": [50, 51, 52],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "resource_usage.png"
            figure = plot_resource_usage(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)

    def test_correlation_matrix_plot(self):
        data = pd.DataFrame(
            {
                "cpu": [20, 25, 30],
                "ram": [60, 65, 70],
                "disk": [50, 51, 52],
                "bytes_sent": [100, 120, 140],
                "bytes_received": [200, 220, 240],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "correlation_matrix.png"
            figure = plot_correlation_matrix(data, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)
            plt.close(figure)


if __name__ == "__main__":
    unittest.main()
