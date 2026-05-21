from __future__ import annotations

import logging
import sys
from pathlib import Path

TFT_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = TFT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from reporting.direction import DirRun, RepCfg, RepOpt, RepPath, ReportRunner, run_report

__all__ = [
    "RepCfg",
    "RepOpt",
    "RepPath",
    "ReportRunner",
    "DirRun",
    "run_report",
]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_report(mode="TEST", timeframe="MEDIUM")
    print(f"saved report -> {out.all}")
