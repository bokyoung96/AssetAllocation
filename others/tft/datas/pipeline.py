from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from tqdm import tqdm

from .io import make_panel, read_close


def _calendar_known(
    dates: pd.DatetimeIndex, *, selected_names: tuple[str, ...] | None = None
) -> tuple[np.ndarray, tuple[str, ...]]:
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    dow = idx.dayofweek.to_numpy(dtype=np.float32)  # 0..6
    month = idx.month.to_numpy(dtype=np.float32)  # 1..12
    day = idx.day.to_numpy(dtype=np.float32)  # 1..31
    is_month_end = np.asarray(idx.is_month_end, dtype=np.float32)
    is_month_start = np.asarray(idx.is_month_start, dtype=np.float32)

    dow_sin = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    mon_sin = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    mon_cos = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)
    day_sin = np.sin(2.0 * np.pi * (day - 1.0) / 31.0).astype(np.float32)
    day_cos = np.cos(2.0 * np.pi * (day - 1.0) / 31.0).astype(np.float32)

    data = {
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "mon_sin": mon_sin,
        "mon_cos": mon_cos,
        "day_sin": day_sin,
        "day_cos": day_cos,
        "is_month_end": is_month_end,
        "is_month_start": is_month_start,
    }
    names = tuple(data.keys()) if selected_names is None else tuple(selected_names)
    unknown = [k for k in names if k not in data]
    if unknown:
        raise ValueError(f"Unknown known feature names: {unknown}")
    known = np.stack([data[n] for n in names], axis=1).astype(np.float32, copy=False)
    return known, names


def _clean_sector_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.astype("string")
    out = out.apply(lambda s: s.str.strip())
    out = out.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "#N/A": pd.NA,
            "#N/A N/A": pd.NA,
            "#VALUE!": pd.NA,
        }
    )
    return out


def _encode_sector(df: pd.DataFrame) -> tuple[np.ndarray, int]:
    vals = df.to_numpy(dtype=object, copy=False)
    flat = pd.Series(vals.reshape(-1), dtype="string")
    codes, uniques = pd.factorize(flat, sort=True)
    codes = codes.reshape(vals.shape).astype(np.int32, copy=False)
    # 0 is reserved for unknown/na.
    out = codes + 1
    out[codes < 0] = 0
    card = int(len(uniques)) + 1
    return out, card


def _load_sector_codes(
    *,
    sector_path: Path,
    dates: pd.DatetimeIndex,
    assets: np.ndarray,
    levels: tuple[str, ...],
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    if not Path(sector_path).exists():
        raise FileNotFoundError(f"sector parquet not found: {sector_path}")
    sec = pd.read_parquet(sector_path)
    if not isinstance(sec.index, pd.DatetimeIndex):
        sec.index = pd.to_datetime(sec.index)
    sec = sec.sort_index()
    if not isinstance(sec.columns, pd.MultiIndex):
        raise ValueError("sector parquet must have MultiIndex columns: (level, ticker).")
    if sec.columns.nlevels < 2:
        raise ValueError("sector parquet columns must have at least two levels: (level, ticker).")

    tickers = pd.Index(assets.astype(str))
    available_levels = set(map(str, sec.columns.get_level_values(0).astype(str)))
    mats: list[np.ndarray] = []
    cards: list[int] = []
    used_levels: list[str] = []
    logger = logging.getLogger(__name__)

    for lv in levels:
        lv_key = str(lv)
        if lv_key not in available_levels:
            logger.warning("sector level missing in parquet: %s (filled with 0/unknown)", lv_key)
            mats.append(np.zeros((len(dates), len(tickers)), dtype=np.int32))
            cards.append(1)
            used_levels.append(lv_key)
            continue

        lv_df = sec.xs(lv_key, axis=1, level=0, drop_level=True)
        lv_df = lv_df.reindex(index=dates, columns=tickers)
        lv_df = _clean_sector_frame(lv_df).ffill()
        encoded, card = _encode_sector(lv_df)
        mats.append(encoded)
        cards.append(int(card))
        used_levels.append(lv_key)

    if not mats:
        empty = np.zeros((len(dates), len(tickers), 0), dtype=np.int32)
        return empty, tuple(), tuple()
    codes = np.stack(mats, axis=-1).astype(np.int32, copy=False)
    return codes, tuple(used_levels), tuple(cards)


@dataclass(frozen=True)
class Bundle:
    panel: Any
    idx: WindowIndex
    known: np.ndarray  # (steps, n_known)
    known_names: tuple[str, ...]
    sector_codes: np.ndarray | None = None  # (steps, assets, n_levels) int32
    sector_levels: tuple[str, ...] = ()
    sector_cardinalities: tuple[int, ...] = ()


@dataclass(frozen=True)
class WindowIndex:
    start: np.ndarray  # (n,) int32 start positions in panel.dates
    asset_idx: np.ndarray  # (n,) int32 asset positions in panel.assets
    targets: np.ndarray  # (n,) float32
    dates: np.ndarray  # (n,) datetime64[ns] of base date (t_idx)


def build_index(cfg, *, panel: Any) -> WindowIndex:
    close_df = read_close(assets=panel.assets)
    close = close_df.xs("close", level=0, axis=1) if isinstance(close_df.columns, pd.MultiIndex) else close_df
    close = close.reindex(index=panel.dates, columns=panel.assets.astype(str))
    close_vals = close.to_numpy(dtype=np.float64, copy=False)

    steps, n_assets, _ = panel.values.shape
    max_start = steps - cfg.lookback - cfg.horizon
    if max_start <= 0:
        raise ValueError("Not enough history for lookback+horizon.")

    min_valid = int(np.ceil(cfg.lookback * float(cfg.min_valid)))
    estimated_windows = ((max_start + 1) // cfg.stride) * n_assets

    starts = np.empty(estimated_windows, dtype=np.int32)
    asset_idx = np.empty(estimated_windows, dtype=np.int32)
    targets = np.empty(estimated_windows, dtype=np.float32)
    dates = np.empty(estimated_windows, dtype="datetime64[ns]")
    counter = 0
    log_dates = []
    log_univ = []
    log_valid = []
    log_min_assets = []

    pbar = tqdm(range(0, max_start + 1, cfg.stride), desc="tft windows", leave=False)
    for s in pbar:
        e = s + cfg.lookback
        t_idx = e - 1

        mask = panel.mask[s:e]
        counts = mask.sum(axis=0)

        base = close_vals[t_idx]
        fut = close_vals[t_idx + cfg.horizon]
        fut_ok = np.isfinite(base) & np.isfinite(fut) & (base != 0.0)
        ok = (counts >= min_valid) & fut_ok
        idx = np.where(ok)[0]

        ratio = float(getattr(cfg, "min_assets_ratio", 0.25))
        floor = int(getattr(cfg, "min_assets_floor", 190))
        if panel.univ_counts is not None:
            n_univ = int(panel.univ_counts[t_idx])
            min_assets_dyn = max(int(cfg.min_assets), int(np.ceil(n_univ * ratio)))
            min_assets_dyn = max(floor, min_assets_dyn)
            min_assets_dyn = min(min_assets_dyn, max(n_univ, 1))
        else:
            n_univ = int(n_assets)
            min_assets_dyn = max(int(cfg.min_assets), floor)
        if idx.size < min_assets_dyn:
            continue

        n_valid = idx.size
        log_dates.append(panel.dates[t_idx].to_datetime64())
        log_univ.append(int(n_univ))
        log_valid.append(int(n_valid))
        log_min_assets.append(int(min_assets_dyn))
        pbar.set_postfix({"valid": int(n_valid), "univ": int(n_univ), "min": int(min_assets_dyn)})

        ret = (fut[idx] / base[idx]) - 1.0
        if cfg.label_type == "classification":
            y = (ret > cfg.threshold).astype(np.float32)
        else:
            y = ret.astype(np.float32)

        starts[counter : counter + n_valid] = np.int32(s)
        asset_idx[counter : counter + n_valid] = idx.astype(np.int32, copy=False)
        targets[counter : counter + n_valid] = y
        dates[counter : counter + n_valid] = panel.dates[t_idx].to_datetime64()
        counter += n_valid

    if counter == 0:
        raise RuntimeError("No windows created; relax min_assets/min_valid or check data coverage.")

    if panel.univ_counts is not None:
        logger = logging.getLogger(__name__)
        logger.info(
            "univ(base-date) coverage: dates=%d min=%d median=%.1f max=%d",
            len(panel.univ_counts),
            int(np.min(panel.univ_counts)),
            float(np.median(panel.univ_counts)),
            int(np.max(panel.univ_counts)),
        )

    if log_dates:
        stats = pd.DataFrame(
            {
                "date": pd.to_datetime(log_dates),
                "universe": log_univ,
                "valid": log_valid,
                "min_assets": log_min_assets,
            }
        )
        summary = stats.groupby("date", as_index=False).agg(
            universe=("universe", "max"),
            valid=("valid", "sum"),
            min_assets=("min_assets", "max"),
        )
        logger = logging.getLogger(__name__)
        valid_arr = np.asarray(summary["valid"], dtype=np.float64)
        univ_arr = np.asarray(summary["universe"], dtype=np.float64)
        logger.warning(
            "window stats: dates=%d valid_min=%d valid_med=%.1f valid_max=%d univ_min=%d univ_med=%.1f univ_max=%d",
            len(summary),
            int(valid_arr.min()),
            float(np.median(valid_arr)),
            int(valid_arr.max()),
            int(univ_arr.min()),
            float(np.median(univ_arr)),
            int(univ_arr.max()),
        )

    return WindowIndex(
        start=starts[:counter].copy(),
        asset_idx=asset_idx[:counter].copy(),
        targets=targets[:counter].copy(),
        dates=dates[:counter].copy(),
    )


class StockDataset(TorchDataset):
    """
    TFT batch interface.
    - x_past_observed: observed features for lookback window
    - x_known_past: known calendar features in lookback window
    - x_known_future: known calendar features for decoder window
    - x_past_valid: encoder validity mask (True=valid, False=padding/invalid)
    - asset_id: static identity embedding id
    - sector_id: static sector hierarchy ids (optional)
    """

    def __init__(self, bundle: Bundle, *, lookback: int, horizon: int):
        self.bundle = bundle
        self.lookback = int(lookback)
        self.horizon = int(horizon)

    def __len__(self) -> int:
        return int(self.bundle.idx.targets.shape[0])

    def __getitem__(self, i: int) -> Dict:
        s = int(self.bundle.idx.start[i])
        a = int(self.bundle.idx.asset_idx[i])
        e = s + self.lookback
        f = e + self.horizon
        t_idx = e - 1

        x_obs = self.bundle.panel.values[s:e, a, :]
        x_k_past = self.bundle.known[s:e, :]
        x_k_fut = self.bundle.known[e:f, :]
        x_valid = self.bundle.panel.mask[s:e, a].astype(np.bool_, copy=False)

        out: Dict[str, Any] = {
            "x_past_observed": torch.from_numpy(np.ascontiguousarray(x_obs)),
            "x_known_past": torch.from_numpy(np.ascontiguousarray(x_k_past)),
            "x_known_future": torch.from_numpy(np.ascontiguousarray(x_k_fut)),
            "x_past_valid": torch.from_numpy(np.ascontiguousarray(x_valid)),
            "asset_id": torch.tensor(a, dtype=torch.long),
            "label": torch.tensor(int(self.bundle.idx.targets[i]), dtype=torch.long),
            "date": str(self.bundle.idx.dates[i]),
            "asset": str(self.bundle.panel.assets[a]),
        }
        if self.bundle.sector_codes is not None and self.bundle.sector_codes.shape[2] > 0:
            sector_vec = self.bundle.sector_codes[t_idx, a, :].astype(np.int64, copy=False)
            out["sector_id"] = torch.from_numpy(np.ascontiguousarray(sector_vec))
        return out


def load_bundle(cfg) -> Bundle:
    feat_path = cfg.features_dir / cfg.features_file
    norm = cfg.norm
    if cfg.norm == "asset" and str(cfg.norm_scope).lower() == "split":
        # split normalization is applied later in train/eval.
        norm = "none"
    panel = make_panel(
        features=cfg.observed_features,
        norm=norm,
        features_path=feat_path,
        universe_path=cfg.universe_path,
    )
    idx = build_index(cfg, panel=panel)
    known, known_names = _calendar_known(panel.dates, selected_names=cfg.known_features)
    sector_codes = None
    sector_levels: tuple[str, ...] = ()
    sector_cardinalities: tuple[int, ...] = ()
    if tuple(cfg.static_levels):
        sector_codes, sector_levels, sector_cardinalities = _load_sector_codes(
            sector_path=Path(cfg.sector_path),
            dates=panel.dates,
            assets=panel.assets,
            levels=tuple(cfg.static_levels),
        )
    return Bundle(
        panel=panel,
        idx=idx,
        known=known,
        known_names=known_names,
        sector_codes=sector_codes,
        sector_levels=sector_levels,
        sector_cardinalities=sector_cardinalities,
    )


def get_loaders(cfg, *, batch: int, workers: int = 0) -> Dict[str, DataLoader]:
    bundle = load_bundle(cfg)
    ds = StockDataset(bundle, lookback=cfg.lookback, horizon=cfg.horizon)
    return {"all": DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)}
