import numpy as np
import pandas as pd


def score_to_two_asset_weights(
    score: pd.Series,
    *,
    scale: float = 10.0,
    min_spy_weight: float = 0.0,
    max_spy_weight: float = 1.0,
    neutral_spy_weight: float = 0.5,
) -> pd.DataFrame:
    if min_spy_weight > max_spy_weight:
        raise ValueError("min_spy_weight must be less than or equal to max_spy_weight")

    spy_weight = neutral_spy_weight + score.fillna(0.0).astype(float) * float(scale)
    spy_weight = spy_weight.clip(lower=min_spy_weight, upper=max_spy_weight)
    spy_weight = spy_weight.where(score.notna(), neutral_spy_weight)
    weights = pd.DataFrame(
        {
            "SPY US Equity": spy_weight,
            "IEF US Equity": 1.0 - spy_weight,
        },
        index=score.index,
        dtype=float,
    )
    weights = weights.replace([np.inf, -np.inf], np.nan).fillna(
        {"SPY US Equity": neutral_spy_weight, "IEF US Equity": 1.0 - neutral_spy_weight}
    )
    return weights.round(12)


def rebalance_fixed_interval(weights: pd.DataFrame, *, interval: int = 20) -> pd.DataFrame:
    if interval <= 0:
        raise ValueError("interval must be positive")
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    update_positions = list(range(0, len(target), int(interval)))
    updates = target.iloc[update_positions]
    return _forward_fill_updates(target, updates)


def rebalance_calendar_monthly(weights: pd.DataFrame) -> pd.DataFrame:
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    updates = target.groupby(pd.Grouper(freq="ME")).tail(1)
    if len(updates) == 0 or updates.index[0] != target.index[0]:
        updates = pd.concat([target.iloc[[0]], updates]).sort_index()
        updates = updates[~updates.index.duplicated(keep="last")]
    return _forward_fill_updates(target, updates)


def rebalance_weekly(weights: pd.DataFrame, rule: str = "W-FRI") -> pd.DataFrame:
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    weekly_updates = target.resample(rule).last().dropna(how="all")
    updates = pd.concat([target.iloc[[0]], weekly_updates]).sort_index()
    updates = updates[~updates.index.duplicated(keep="last")]
    return _forward_fill_updates(target, updates)


def rebalance_signal_threshold(weights: pd.DataFrame, *, threshold: float = 0.10) -> pd.DataFrame:
    if threshold < 0:
        raise ValueError("threshold must not be negative")
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    held_rows = []
    held = target.iloc[0]
    for _, row in target.iterrows():
        if row.sub(held).abs().max() >= float(threshold):
            held = row
        held_rows.append(held)
    return pd.DataFrame(held_rows, index=target.index, columns=target.columns).round(12)


def apply_rebalance_policy(
    weights: pd.DataFrame,
    *,
    policy: str,
    interval: int = 20,
    threshold: float = 0.10,
) -> pd.DataFrame:
    key = str(policy).strip().lower()
    if key in {"20b", "fixed_20b", "fixed_interval"}:
        return rebalance_fixed_interval(weights, interval=interval)
    if key in {"calendar_monthly", "monthly"}:
        return rebalance_calendar_monthly(weights)
    if key in {"weekly", "w-fri"}:
        return rebalance_weekly(weights)
    if key in {"signal_threshold", "threshold"}:
        return rebalance_signal_threshold(weights, threshold=threshold)
    raise ValueError(f"unknown rebalance policy: {policy}")


def _forward_fill_updates(target: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    updates = updates.reindex(columns=target.columns)
    combined = updates.reindex(target.index.union(updates.index)).sort_index().ffill()
    return combined.reindex(target.index).loc[:, target.columns].round(12)
