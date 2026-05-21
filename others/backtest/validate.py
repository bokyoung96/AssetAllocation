from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


BACKTEST_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKTEST_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtest.bt import Backtest, BacktestParams, BacktestResult
from backtest.profile import ScoreSource, default_score_tag
from backtest.tools import _ensure_datetime_index
from root import DEFAULT_WEIGHT_SCHEME, UNIVERSE_PARQUET


@dataclass(frozen=True)
class ValidateConfig:
    score_source: str | ScoreSource = ScoreSource.TRANSFORMER
    score_tag: str | int | None = None
    score_dir: Optional[Path] = None
    score_pattern: str = "*.parquet"
    score_pick: str = "latest"
    weight_scheme: str = DEFAULT_WEIGHT_SCHEME
    quantiles: int = 5
    aum: float = 1_000_000.0
    trade_cost_bps: float = 10.0
    equity_abs_tol: float = 25.0
    equity_rel_tol: float = 5e-5

    def to_params(self) -> BacktestParams:
        tag = self.score_tag if self.score_tag is not None else default_score_tag(self.score_source)
        return BacktestParams(
            score_tag=tag,
            score_source=self.score_source,
            score_dir=self.score_dir,
            score_pattern=self.score_pattern,
            score_pick=self.score_pick,
            weight_scheme=self.weight_scheme,
            quantiles=self.quantiles,
            aum=self.aum,
            trade_cost_bps=self.trade_cost_bps,
        )


class BacktestValidator:
    def __init__(self, config: ValidateConfig) -> None:
        self.config = config

    def _load_universe(self, result: BacktestResult) -> pd.DataFrame:
        univ = pd.read_parquet(UNIVERSE_PARQUET)
        univ = _ensure_datetime_index(univ)
        univ = univ.reindex(index=result.score.index, columns=result.score.columns)
        univ = univ.fillna(False).astype(bool)
        return univ

    def _counts_from_quantiles(self, quant: pd.DataFrame, quantiles: int) -> pd.DataFrame:
        labels = [f"q{i}" for i in range(1, quantiles + 1)]
        counts = pd.DataFrame(index=quant.index, columns=labels, dtype=float)
        for q in range(1, quantiles + 1):
            counts[f"q{q}"] = (quant == q).sum(axis=1)
        return counts

    def run(self) -> pd.DataFrame:
        cfg = self.config
        params = cfg.to_params()
        result = Backtest(params).run()

        quant = result.quantiles
        score = result.score
        price = result.price
        universe = self._load_universe(result)

        assigned = quant.notna()
        score_reb = score.reindex(quant.index)
        price_reb = price.reindex(quant.index)
        univ_reb = universe.reindex(index=quant.index, columns=quant.columns)

        assigned_score_nan = int((assigned & score_reb.isna()).sum().sum())
        assigned_price_nan = int((assigned & price_reb.isna()).sum().sum())
        assigned_price_le0 = int((assigned & (price_reb <= 0)).sum().sum())
        assigned_univ_false = int((assigned & ~univ_reb).sum().sum())

        invalid_quant = int((assigned & ~quant.isin(range(1, cfg.quantiles + 1))).sum().sum())

        counts_calc = self._counts_from_quantiles(quant, cfg.quantiles)
        counts_diff = float((counts_calc - result.counts).abs().sum().sum())

        cost_rate = cfg.trade_cost_bps / 10000.0
        max_cost_gap = float((result.costs - result.turnover * cost_rate).abs().max().max())

        aum_minus_cost = result.trade_aum - result.costs
        edge_equity = result.equity_curve.reindex(quant.index)
        equity_gap = (edge_equity - aum_minus_cost).abs()
        max_equity_gap_abs = float(equity_gap.max().max())
        max_equity_gap_rel = float((equity_gap.div(result.trade_aum)).replace([np.inf, -np.inf], np.nan).max().max())

        bm_start_gap = None
        if result.benchmark is not None:
            bm_start_gap = float(abs(result.benchmark.iloc[0] - cfg.aum))

        checks = [
            ("assigned_with_score_nan", assigned_score_nan, 0.0, assigned_score_nan == 0),
            ("assigned_with_price_nan", assigned_price_nan, 0.0, assigned_price_nan == 0),
            ("assigned_with_price_le0", assigned_price_le0, 0.0, assigned_price_le0 == 0),
            ("assigned_with_universe_false", assigned_univ_false, 0.0, assigned_univ_false == 0),
            ("invalid_quant_values", invalid_quant, 0.0, invalid_quant == 0),
            ("counts_diff_total", counts_diff, 0.0, counts_diff == 0),
            ("max_abs_cost_minus_turnover_bps", max_cost_gap, 1e-8, max_cost_gap <= 1e-8),
            (
                "max_abs_equity_minus_aum_cost",
                max_equity_gap_abs,
                cfg.equity_abs_tol,
                max_equity_gap_abs <= cfg.equity_abs_tol,
            ),
            (
                "max_rel_equity_minus_aum_cost",
                max_equity_gap_rel,
                cfg.equity_rel_tol,
                max_equity_gap_rel <= cfg.equity_rel_tol,
            ),
        ]

        if bm_start_gap is not None:
            checks.append(("bm_start_gap", bm_start_gap, 1e-6, bm_start_gap <= 1e-6))

        df = pd.DataFrame(checks, columns=["check", "value", "threshold", "ok"])
        df.index.name = "row"
        return df

    def print_report(self) -> pd.DataFrame:
        df = self.run()
        print(df)
        failed = df.loc[~df["ok"]]
        if len(failed) > 0:
            print("\nFailed checks:")
            print(failed)
        return df


if __name__ == "__main__":
    config = ValidateConfig(score_source=ScoreSource.TFT)
    BacktestValidator(config).print_report()
