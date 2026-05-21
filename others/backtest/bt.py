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

from backtest.profile import DEFAULT_SCORE_SOURCE, ScoreSource, default_score_tag
from backtest.tools import (
    _assign_quantiles,
    _align,
    _extract_field,
    _extract_tr,
    _extract_tr_series,
    _rebalance_dates,
    _resolve_score_path,
)
from root import (
    BM_PARQUET,
    DEFAULT_WEIGHT_SCHEME,
    PRICE_PARQUET,
    TFT_ARTIFACTS_DIR,
    TRANSFORMER_ARTIFACTS_DIR,
    UNIVERSE_PARQUET,
    resolve_bm_symbol,
    resolve_weight_scheme,
)

SCORE_DIR_BY_SOURCE = {
    ScoreSource.TRANSFORMER: TRANSFORMER_ARTIFACTS_DIR / "score",
    ScoreSource.TFT: TFT_ARTIFACTS_DIR / "score",
}


def _resolve_score_source(score_source: str | ScoreSource | None) -> ScoreSource:
    return ScoreSource.parse(score_source, default=DEFAULT_SCORE_SOURCE)


def _resolve_score_dir(*, score_source: str | ScoreSource | None, score_dir: Optional[Path]) -> Path:
    if score_dir is not None:
        return Path(score_dir)
    source = _resolve_score_source(score_source)
    return SCORE_DIR_BY_SOURCE[source]


@dataclass(frozen=True)
class BacktestParams:
    score_tag: str | int = default_score_tag(DEFAULT_SCORE_SOURCE)
    score_source: str | ScoreSource = DEFAULT_SCORE_SOURCE
    score_dir: Optional[Path] = None  # overrides score_source when set
    score_pattern: str = "*.parquet"
    score_pick: str = "latest"
    price_path: Path = PRICE_PARQUET
    weight_scheme: str = DEFAULT_WEIGHT_SCHEME  # "equal" or "cap"
    use_bm: bool = True
    bm_path: Path = BM_PARQUET
    bm_column: str = "tr"
    bm_symbol: Optional[str] = None  # auto from weight_scheme when None
    bm_label: str = "bm"
    quantiles: int = 5
    rebalance: str = "M"
    start: Optional[str] = None
    end: Optional[str] = None
    higher_is_better: bool = True
    aum: float = 1_000_000.0  # per-quantile AUM in USD
    trade_cost_bps: float = 10.0


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    counts: pd.DataFrame
    rebalance_dates: pd.DatetimeIndex
    benchmark: Optional[pd.Series] = None
    price_frame: Optional[pd.DataFrame] = None
    score_path: Optional[Path] = None
    score_frame: Optional[pd.DataFrame] = None
    quantile_frame: Optional[pd.DataFrame] = None
    trade_aum_frame: Optional[pd.DataFrame] = None
    turnover_frame: Optional[pd.DataFrame] = None
    cost_frame: Optional[pd.DataFrame] = None

    @property
    def cumulative_return(self) -> pd.DataFrame:
        base = self.equity_curve.iloc[0]
        return self.equity_curve.divide(base).subtract(1.0)

    @property
    def drawdown(self) -> pd.DataFrame:
        peak = self.equity_curve.cummax()
        return self.equity_curve.divide(peak).subtract(1.0)

    @property
    def score(self) -> Optional[pd.DataFrame]:
        return self.score_frame

    @property
    def price(self) -> Optional[pd.DataFrame]:
        return self.price_frame

    @property
    def quantiles(self) -> Optional[pd.DataFrame]:
        return self.quantile_frame

    @property
    def trade_aum(self) -> Optional[pd.DataFrame]:
        return self.trade_aum_frame

    @property
    def selected_score_path(self) -> Optional[Path]:
        return self.score_path

    @property
    def turnover(self) -> Optional[pd.DataFrame]:
        return self.turnover_frame

    @property
    def costs(self) -> Optional[pd.DataFrame]:
        return self.cost_frame


class Backtest:
    def __init__(self, params: BacktestParams) -> None:
        if params.quantiles < 1:
            raise ValueError("quantiles must be >= 1.")
        if params.aum <= 0:
            raise ValueError("aum must be > 0.")
        if params.score_dir is None:
            _resolve_score_source(params.score_source)
        resolve_weight_scheme(params.weight_scheme)
        self.params = params

    def run(self) -> BacktestResult:
        params = self.params
        weight_scheme = resolve_weight_scheme(params.weight_scheme)
        score_dir = _resolve_score_dir(score_source=params.score_source, score_dir=params.score_dir)
        score_path = _resolve_score_path(
            score_dir=score_dir,
            score_pattern=params.score_pattern,
            score_tag=params.score_tag,
            score_pick=params.score_pick,
        )
        score = pd.read_parquet(score_path)
        price = pd.read_parquet(params.price_path)
        tr = _extract_tr(price)
        mcap = _extract_field(price, field="mcap") if weight_scheme == "cap" else None
        universe = pd.read_parquet(UNIVERSE_PARQUET)
        score, tr, universe = _align(score, tr, universe)
        if mcap is not None:
            mcap = mcap.reindex(index=tr.index, columns=tr.columns)

        bm_series = None
        if params.use_bm:
            bm_symbol = resolve_bm_symbol(weight_scheme, bm_symbol=params.bm_symbol)
            bm_price = pd.read_parquet(params.bm_path)
            bm_series = _extract_tr_series(bm_price, column=params.bm_column, symbol=bm_symbol)

        if params.start is not None:
            start_ts = pd.to_datetime(params.start)
            score = score.loc[score.index >= start_ts]
            tr = tr.loc[tr.index >= start_ts]
            universe = universe.loc[universe.index >= start_ts]
            if mcap is not None:
                mcap = mcap.loc[mcap.index >= start_ts]
            if bm_series is not None:
                bm_series = bm_series.loc[bm_series.index >= start_ts]
        if params.end is not None:
            end_ts = pd.to_datetime(params.end)
            score = score.loc[score.index <= end_ts]
            tr = tr.loc[tr.index <= end_ts]
            universe = universe.loc[universe.index <= end_ts]
            if mcap is not None:
                mcap = mcap.loc[mcap.index <= end_ts]
            if bm_series is not None:
                bm_series = bm_series.loc[bm_series.index <= end_ts]

        score = score.where(universe)
        first_valid = score.dropna(how="all").index.min()
        if first_valid is None:
            raise ValueError("Score data has no valid rows after alignment.")
        score = score.loc[first_valid:]
        tr = tr.loc[first_valid:]
        universe = universe.loc[first_valid:]
        if mcap is not None:
            mcap = mcap.loc[first_valid:]
        if bm_series is not None:
            bm_series = bm_series.reindex(tr.index).ffill()
            if pd.isna(bm_series.iloc[0]):
                raise ValueError("Benchmark missing at start date; set start or adjust bm_path.")

        rebal_dates = _rebalance_dates(tr.index, freq=params.rebalance)
        if len(rebal_dates) < 2:
            raise ValueError("Not enough dates to run backtest.")

        labels = [f"q{i}" for i in range(1, params.quantiles + 1)]
        equity = pd.DataFrame(index=tr.index, columns=labels, dtype=float)
        counts = pd.DataFrame(0, index=rebal_dates[:-1], columns=labels, dtype=int)
        trade_aum = pd.DataFrame(index=rebal_dates[:-1], columns=labels, dtype=float)
        turnover = pd.DataFrame(index=rebal_dates[:-1], columns=labels, dtype=float)
        costs = pd.DataFrame(index=rebal_dates[:-1], columns=labels, dtype=float)
        quantile_frame = pd.DataFrame(index=rebal_dates[:-1], columns=score.columns, dtype=float)
        capital = pd.Series(params.aum, index=labels, dtype=float)
        positions: dict[str, pd.Series] = {label: pd.Series(dtype=float) for label in labels}
        cost_rate = float(params.trade_cost_bps) / 10000.0

        for i in range(len(rebal_dates) - 1):
            start_dt = rebal_dates[i]
            end_dt = rebal_dates[i + 1]
            prices_t_all = tr.loc[start_dt]
            mcap_t_all = mcap.loc[start_dt] if mcap is not None else None
            scores_t = score.loc[start_dt]
            if not params.higher_is_better:
                scores_t = -scores_t
            prices_t = prices_t_all
            valid = scores_t.notna() & prices_t.notna() & (prices_t > 0)
            if mcap_t_all is not None:
                valid = valid & mcap_t_all.notna() & (mcap_t_all > 0)
            scores_t = scores_t[valid]
            prices_t = prices_t[valid]

            trade_aum.loc[start_dt, :] = capital.values
            groups = _assign_quantiles(scores_t, params.quantiles)
            for q in range(1, params.quantiles + 1):
                label = f"q{q}"
                tickers = groups[q]
                counts.loc[start_dt, label] = len(tickers)
                if tickers:
                    quantile_frame.loc[start_dt, tickers] = q
                if len(tickers) == 0:
                    equity.loc[start_dt:end_dt, label] = capital[label]
                    continue
                base_prices = prices_t.loc[tickers]
                if weight_scheme == "cap":
                    cap_vals = mcap_t_all.loc[tickers]
                    cap_sum = float(cap_vals.sum())
                    if not np.isfinite(cap_sum) or cap_sum <= 0:
                        equity.loc[start_dt:end_dt, label] = capital[label]
                        continue
                    target_w = cap_vals / cap_sum
                    target_qty = capital[label] * target_w / base_prices
                else:
                    target_qty = capital[label] / len(tickers) / base_prices
                target_qty = target_qty.replace([np.inf, -np.inf], np.nan).dropna()
                if target_qty.empty:
                    equity.loc[start_dt:end_dt, label] = capital[label]
                    continue
                prev_qty = positions[label]
                all_idx = prev_qty.index.union(target_qty.index)
                prices_trade = prices_t_all.reindex(all_idx)
                valid_trade = prices_trade.notna()
                if not valid_trade.any():
                    equity.loc[start_dt:end_dt, label] = capital[label]
                    continue
                prev_qty = prev_qty.reindex(all_idx, fill_value=0.0)[valid_trade]
                target_qty = target_qty.reindex(all_idx, fill_value=0.0)[valid_trade]
                prices_trade = prices_trade[valid_trade]
                trade_notional = (target_qty.sub(prev_qty).abs() * prices_trade).sum()
                cost = trade_notional * cost_rate
                if cost > 0 and capital[label] > 0:
                    scale = max((capital[label] - cost) / capital[label], 0.0)
                    target_qty = target_qty * scale
                    trade_notional = (target_qty.sub(prev_qty).abs() * prices_trade).sum()
                    cost = trade_notional * cost_rate
                turnover.loc[start_dt, label] = trade_notional
                costs.loc[start_dt, label] = cost
                prices_slice = tr.loc[start_dt:end_dt].reindex(columns=target_qty.index).ffill()
                missing_cols = prices_slice.columns[prices_slice.isna().all()]
                if len(missing_cols) > 0:
                    target_qty = target_qty.drop(missing_cols)
                    prices_slice = prices_slice.drop(columns=missing_cols)
                if target_qty.empty:
                    equity.loc[start_dt:end_dt, label] = capital[label]
                    continue
                values = (prices_slice * target_qty).sum(axis=1)
                equity.loc[start_dt:end_dt, label] = values
                capital[label] = float(values.iloc[-1])
                positions[label] = target_qty

        equity = equity.ffill()
        equity.index.name = "date"
        counts.index.name = "rebalance_date"
        trade_aum.index.name = "rebalance_date"
        turnover.index.name = "rebalance_date"
        costs.index.name = "rebalance_date"
        quantile_frame.index.name = "rebalance_date"
        quantile_frame = quantile_frame.astype("Int64")
        if bm_series is not None:
            bm_qty = params.aum / float(bm_series.iloc[0])
            bm_equity = bm_series * bm_qty
            bm_equity.name = params.bm_label
        else:
            bm_equity = None
        return BacktestResult(
            equity_curve=equity,
            counts=counts,
            rebalance_dates=rebal_dates,
            benchmark=bm_equity,
            price_frame=tr,
            score_path=score_path,
            score_frame=score,
            quantile_frame=quantile_frame,
            trade_aum_frame=trade_aum,
            turnover_frame=turnover,
            cost_frame=costs,
        )
