from system_monitor import COLUMNS

import pandas as pd

from pathlib import Path


path = Path(__file__).resolve().parent / "system_metrics.csv"
pd.DataFrame(columns=COLUMNS).to_csv(path, index=False)
print(f"Dataset created: {path}")