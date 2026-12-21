import argparse
import time
from datetime import datetime

from system_monitor import append_metric, collect_metrics
from database import insert_metrics


def run(interval: float, count: int = None):
    print("Starting continuous system monitoring. Press Ctrl+C to stop.")
    collected = 0
    try:
        while count is None or collected < count:
            metric = collect_metrics(cpu_interval=min(interval, 1.0))
            row = append_metric(metric)
            insert_metrics(row)
            collected += 1
            print(
                f"{datetime.now():%Y-%m-%d %H:%M:%S} "
                f"CPU={metric['cpu']}% RAM={metric['ram']}% "
                f"Disk={metric['disk']}%"
            )
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect local system metrics continuously")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--count", type=int, default=None,
                        help="Collect a finite number of records, then stop.")
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        raise SystemExit("--count must be at least 1.")
    run(args.interval, args.count)