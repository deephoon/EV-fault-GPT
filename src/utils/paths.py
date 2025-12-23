from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORT_FIG = ROOT / "reports" / "figures"

for p in [DATA_RAW, DATA_INTERIM, DATA_PROCESSED, REPORT_FIG]:
    p.mkdir(parents=True, exist_ok=True)
