from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, Optional, Union
import re

import numpy as np
import pandas as pd


def _ensure_datetime_index(data: Union[pd.DataFrame, pd.Series]) -> Union[pd.DataFrame, pd.Series]:
    if not isinstance(data.index, pd.DatetimeIndex):
        data = data.copy()
        data.index = pd.to_datetime(data.index)
    data.index.name = "date"
    return data.sort_index()


def _maybe_multiindex_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        return df
    parsed = []
    tuple_found = False
    for c in df.columns:
        if isinstance(c, tuple):
            parsed.append(c)
            tuple_found = True
            continue
        if isinstance(c, str) and c.startswith("(") and c.endswith(")"):
            try:
                val = ast.literal_eval(c)
                parsed.append(val)
                tuple_found = tuple_found or isinstance(val, tuple)
                continue
            except Exception:
                pass
        parsed.append(c)
    if not tuple_found:
        return df
    out = df.copy()
    out.columns = pd.MultiIndex.from_tuples(parsed)
    return out


def _extract_field(price: pd.DataFrame, *, field: str) -> pd.DataFrame:
    price = _maybe_multiindex_columns(price)
    if isinstance(price.columns, pd.MultiIndex):
        if field in price.columns.get_level_values(0):
            out = price[field]
        elif field in price.columns.get_level_values(-1):
            out = price.xs(field, axis=1, level=-1)
        else:
            raise KeyError(f"Missing '{field}' in price columns.")
    else:
        if field not in price.columns:
            raise KeyError(f"Missing '{field}' column in price data.")
        out = price[field]
        if isinstance(out, pd.Series):
            raise ValueError(f"price[{field!r}] resolved to a Series; expected a DataFrame of tickers.")
    return _ensure_datetime_index(out)


def _extract_tr(price: pd.DataFrame) -> pd.DataFrame:
    return _extract_field(price, field="tr")


def _extract_tr_series(
    price: Union[pd.DataFrame, pd.Series],
    column: str = "tr",
    *,
    symbol: Optional[str] = None,
) -> pd.Series:
    if isinstance(price, pd.Series):
        series = price
    elif isinstance(price, pd.DataFrame):
        price = _maybe_multiindex_columns(price)
        if isinstance(price.columns, pd.MultiIndex):
            if column in price.columns.get_level_values(0):
                series = price[column]
            elif column in price.columns.get_level_values(-1):
                series = price.xs(column, axis=1, level=-1)
            else:
                raise KeyError(f"Missing '{column}' in price columns.")
        else:
            if column not in price.columns:
                raise KeyError(f"Missing '{column}' column in price data.")
            series = price[column]
    else:
        raise TypeError(f"Unsupported benchmark type: {type(price)!r}")

    if isinstance(series, pd.DataFrame):
        if symbol is not None and str(symbol).strip():
            bm_symbol = str(symbol).strip()
            if bm_symbol not in series.columns:
                cols = [str(c) for c in series.columns]
                raise KeyError(f"Benchmark symbol {bm_symbol!r} not found in columns: {cols}")
            series = series[bm_symbol]
        elif series.shape[1] == 1:
            series = series.iloc[:, 0]
        else:
            cols = [str(c) for c in series.columns]
            raise ValueError(f"Benchmark series must be a single column. Available symbols: {cols}")

    series = _ensure_datetime_index(series)
    return series


def _rebalance_dates(index: Iterable[pd.Timestamp], freq: str = "M") -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index).sort_values()
    if idx.empty:
        return idx
    freq = freq.upper()
    if freq == "M":
        dates = idx.to_series().groupby(idx.to_period("M")).max().values
    elif freq == "MS":
        dates = idx.to_series().groupby(idx.to_period("M")).min().values
    else:
        raise ValueError("freq must be 'M' (month-end) or 'MS' (month-start).")
    dates = list(pd.DatetimeIndex(dates))
    if dates[0] != idx[0]:
        dates.insert(0, idx[0])
    if dates[-1] != idx[-1]:
        dates.append(idx[-1])
    return pd.DatetimeIndex(sorted(set(dates)))


def _assign_quantiles(scores: pd.Series, quantiles: int) -> Dict[int, list]:
    groups = {i: [] for i in range(1, quantiles + 1)}
    clean = scores.dropna()
    if len(clean) < quantiles:
        return groups
    ranks = clean.rank(method="first")
    pct = ranks / len(clean)
    edges = np.linspace(0, 1, quantiles + 1)
    buckets = np.digitize(pct.to_numpy(), edges[1:-1], right=True)
    for ticker, bucket in zip(clean.index, buckets):
        groups[int(bucket) + 1].append(ticker)
    return groups


def _resolve_score_path(
    *,
    score_dir: Path,
    score_pattern: str = "*.parquet",
    score_tag: Optional[object],
    score_pick: str = "latest",
) -> Path:
    if score_tag is None:
        raise ValueError("score_tag is required to select a score file.")

    if not score_dir.exists():
        raise FileNotFoundError(f"score directory not found: {score_dir}")

    candidates = list(score_dir.rglob(score_pattern))
    key = str(score_tag).strip()
    if not key:
        raise ValueError("score_tag must be non-empty.")
    pattern = re.compile(rf"{re.escape(key)}(\D|$)")
    candidates = [p for p in candidates if pattern.search(p.name)]

    if not candidates:
        sample = sorted([p.name for p in score_dir.rglob(score_pattern)])[:20]
        hint = f" Available files(sample): {', '.join(sample)}" if sample else ""
        raise FileNotFoundError(f"No score parquet files found under: {score_dir} for tag '{key}'.{hint}")

    pick = score_pick.lower()
    if pick in {"latest", "mtime"}:
        return max(candidates, key=lambda p: p.stat().st_mtime)
    if pick in {"name", "lex"}:
        return sorted(candidates)[-1]
    if pick in {"first"}:
        return sorted(candidates)[0]
    raise ValueError("score_pick must be one of: latest, mtime, name, lex, first.")


def _align(
    score: pd.DataFrame,
    price_tr: pd.DataFrame,
    universe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score = _ensure_datetime_index(score)
    price_tr = _ensure_datetime_index(price_tr)
    universe = _ensure_datetime_index(universe).astype("boolean")

    common_index = score.index.intersection(price_tr.index).intersection(universe.index)
    common_index = pd.DatetimeIndex(common_index).sort_values()
    if common_index.empty:
        raise ValueError("No overlapping dates among score, price, and universe.")

    score = score.reindex(common_index)
    price_tr = price_tr.reindex(common_index)

    common_cols = score.columns.intersection(price_tr.columns).intersection(universe.columns)
    if common_cols.empty:
        raise ValueError("No overlapping tickers among score, price, and universe.")

    score = score[common_cols]
    price_tr = price_tr[common_cols]
    universe = universe.reindex(index=common_index, columns=common_cols).fillna(False).astype(bool)
    return score, price_tr, universe
