from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

TFT_DIR = Path(__file__).resolve().parents[1]
GRADS_DIR = TFT_DIR.parent
if str(GRADS_DIR) not in sys.path:
    sys.path.insert(0, str(GRADS_DIR))

from root import UNIVERSE_PARQUET

from tft.core.params import TFTParams, build_name, resolve_config_path
from tft.datas.read import ScoreReader


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def _pct_tag(pct: float) -> str:
    x = float(pct)
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6g}".replace(".", "p")


@dataclass(frozen=True)
class ScorePaths:
    root_dir: Path
    run_name: str
    out_root: Path

    @staticmethod
    def from_reader(reader: ScoreReader) -> "ScorePaths":
        out_root = Path(reader.paths.out_root).resolve()
        return ScorePaths(
            root_dir=Path(GRADS_DIR).resolve(),
            run_name=str(reader.paths.run_name),
            out_root=out_root,
        )


class TradeScore:
    def __init__(
        self,
        *,
        scores: ScoreReader,
        select_pct: float = 10.0,
        higher_is_better: bool = True,
        universe_path: Path = UNIVERSE_PARQUET,
    ):
        self.scores = scores
        self.paths = ScorePaths.from_reader(scores)
        self.select_pct = float(select_pct)
        self.higher_is_better = bool(higher_is_better)
        self.universe_path = Path(universe_path)
        if not (0.0 < self.select_pct <= 100.0):
            raise ValueError("select_pct must be in (0, 100].")

    def _load_universe(self) -> pd.DataFrame:
        uni = pd.read_parquet(self.universe_path)
        uni = _ensure_datetime_index(uni)
        return uni.astype("boolean")

    @property
    def universe_mask(self) -> pd.DataFrame:
        base = _ensure_datetime_index(self.scores.full)
        uni = self._load_universe()
        mask = uni.astype(bool).reindex(index=base.index, columns=base.columns, fill_value=False)
        return mask

    @property
    def score_full(self) -> pd.DataFrame:
        df = _ensure_datetime_index(self.scores.full)
        return df.where(self.universe_mask)

    @property
    def trade_mask(self) -> pd.DataFrame:
        s = self.score_full
        p = self.select_pct / 100.0
        # higher score -> stronger long signal by default
        pct_rank = s.rank(axis=1, pct=True, ascending=(not self.higher_is_better), na_option="keep")
        sel = pct_rank <= p
        sel = sel & self.universe_mask
        return sel.astype(bool)

    @property
    def final_score(self) -> pd.DataFrame:
        return self.score_full.where(self.trade_mask)

    @property
    def counts(self) -> pd.DataFrame:
        n_univ = self.universe_mask.sum(axis=1).astype(int)
        n_sel = self.trade_mask.sum(axis=1).astype(int)
        df = pd.DataFrame({"n_universe": n_univ, "n_selected": n_sel})
        df.index.name = "date"
        return df

    def plot_counts(self, *, figsize: tuple[int, int] = (12, 4)):
        c = self.counts
        fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
        ax.plot(c.index, c["n_selected"], label="n_selected")
        ax.plot(c.index, c["n_universe"], label="n_universe", alpha=0.5)
        ax.set_title(
            f"Selected tickers per date (select_pct={self.select_pct:g}%, higher_is_better={self.higher_is_better})"
        )
        ax.legend()
        return fig, ax

    def save(self, *, out_path: Optional[Path] = None) -> Path:
        out = Path(out_path) if out_path is not None else (self.paths.out_root / "final_score.parquet")
        out.parent.mkdir(parents=True, exist_ok=True)
        self.final_score.to_parquet(out)
        return out


def save_multi(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    select_pcts: list[float],
    higher_is_better: bool = True,
    universe_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    prefix: str = "tft_score",
) -> dict[float, Path]:
    cfg_path = resolve_config_path(config_path)
    sr = ScoreReader.from_config(mode=mode, timeframe=timeframe, config_path=cfg_path)
    params = TFTParams(config_path=cfg_path)
    cfg = params.get_config(mode=mode, timeframe=timeframe)
    run_name = build_name(
        cfg.mode,
        cfg.rolling_train_years,
        cfg.rolling_test_years,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
    )
    if universe_path is None:
        universe_path = cfg.universe_path

    if out_dir is not None:
        out_base = Path(out_dir)
    else:
        out_base = Path(cfg.score_dir) / run_name
    out_base.mkdir(parents=True, exist_ok=True)

    paths: dict[float, Path] = {}
    for pct in select_pcts:
        ts = TradeScore(
            scores=sr,
            select_pct=float(pct),
            higher_is_better=higher_is_better,
            universe_path=Path(universe_path),
        )
        tag = _pct_tag(float(pct))
        path = out_base / f"{prefix}_{tag}.parquet"
        paths[float(pct)] = ts.save(out_path=path)
    return paths


if __name__ == "__main__":
    paths = save_multi(
        mode="TEST",
        timeframe="MEDIUM",
        select_pcts=list(range(10, 101, 10)),
        higher_is_better=True,
    )
    for pct, path in paths.items():
        print(f"saved select_pct={pct:g} -> {path}")
