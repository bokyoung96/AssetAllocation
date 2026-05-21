from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

TFT_DIR = Path(__file__).resolve().parents[1]
GRADS_DIR = TFT_DIR.parent
if str(GRADS_DIR) not in sys.path:
    sys.path.insert(0, str(GRADS_DIR))

from tft.scripts.evaluate import evaluate
from tft.scripts.score import save_multi
from tft.scripts.train import train


def run_all(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    epochs: Optional[int] = None,
    select_pcts: list[float] = [10, 20, 30, 40, 50],
) -> dict[float, Path]:
    train(mode=mode, timeframe=timeframe, config_path=config_path, epochs=epochs)
    evaluate(mode=mode, timeframe=timeframe, config_path=config_path)
    return save_multi(
        mode=mode,
        timeframe=timeframe,
        config_path=config_path,
        select_pcts=[float(x) for x in select_pcts],
        higher_is_better=True,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_all(mode="TEST", timeframe="MEDIUM")
    for pct, path in out.items():
        print(f"saved {pct:g}% -> {path}")
