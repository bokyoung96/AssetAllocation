from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from ..core.params import TFTParams, build_name


@dataclass(frozen=True)
class ScorePaths:
    run_name: str
    out_root: Path

    def full(self) -> Path:
        return self.out_root / "score_full.parquet"


class ScoreReader:
    def __init__(self, *, run_name: str, out_root: Path):
        self.paths = ScorePaths(run_name=run_name, out_root=Path(out_root).resolve())
        self._full = self._read(self.paths.full())

    @staticmethod
    def from_config(
        *,
        mode: str = "TEST",
        timeframe: str = "MEDIUM",
        config_path: Optional[Path] = None,
    ) -> "ScoreReader":
        params = TFTParams(config_path=config_path)
        cfg = params.get_config(mode=mode, timeframe=timeframe)
        run_name = build_name(
            cfg.mode,
            cfg.rolling_train_years,
            cfg.rolling_test_years,
            lookback=cfg.lookback,
            horizon=cfg.horizon,
        )
        return ScoreReader(run_name=run_name, out_root=Path(cfg.output_dir) / run_name)

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Missing score file: {path}")
        return pd.read_parquet(path)

    @property
    def full(self) -> pd.DataFrame:
        return self._full
