from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

TRANSFORMER_DIR = Path(__file__).resolve().parents[1]
GRADS_DIR = TRANSFORMER_DIR.parent
if str(GRADS_DIR) not in sys.path:
    sys.path.insert(0, str(GRADS_DIR))

from root import UNIVERSE_PARQUET

from transformer.core.model import Transformer
from transformer.core.params import TransformerConfig, TransformerParams, build_name
from transformer.core.utils import DeviceSelector
from transformer.datas.io import asset_norm_split
from transformer.datas.pipeline import load_bundle, StockDataset


logger = logging.getLogger(__name__)


def _label_years(idx, *, dates: pd.DatetimeIndex, lookback: int, horizon: int) -> np.ndarray:
    t_idx = idx.start + int(lookback) - 1
    label_idx = t_idx + int(horizon)
    label_dates = dates[label_idx]
    return pd.to_datetime(label_dates).year.astype(int)


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def _sample_univ_mask(
    idx,
    *,
    panel,
    lookback: int,
    path: Path = UNIVERSE_PARQUET,
    align_to: str = "base",
) -> np.ndarray:
    uni = pd.read_parquet(path)
    uni = _ensure_datetime_index(uni)
    uni = uni.astype("boolean")
    uni = uni.reindex(index=panel.dates, columns=panel.assets.astype(str)).fillna(False)
    arr = uni.to_numpy(dtype=bool, copy=False)
    dates = panel.dates.to_numpy()

    if align_to == "label":
        target_dates = idx.dates
    elif align_to == "base":
        base_pos = idx.start + int(lookback) - 1
        target_dates = dates[base_pos]
    else:
        raise ValueError("align_to must be 'label' or 'base'")

    pos = np.searchsorted(dates, target_dates)
    ok = (pos >= 0) & (pos < len(dates)) & (dates[pos] == target_dates)
    out = np.zeros(idx.targets.shape[0], dtype=bool)
    out[ok] = arr[pos[ok], idx.asset_idx[ok]]
    return out


def _rolling_splits(cfg: TransformerConfig, years: np.ndarray) -> list[tuple[list[int], list[int]]]:
    uniq = sorted({int(y) for y in years})
    tr = int(cfg.rolling_train_years)
    te = int(cfg.rolling_test_years)
    st = int(cfg.rolling_step_years)
    out = []
    for start in range(0, len(uniq) - tr - te + 1, st):
        train_years = uniq[start : start + tr]
        test_years = uniq[start + tr : start + tr + te]
        out.append((train_years, test_years))
    if not out:
        raise ValueError("Not enough years for rolling split.")
    return out


def evaluate(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    out: Optional[Path] = None,
) -> Path:
    params = TransformerParams(config_path=config_path)
    cfg = params.get_config(mode=mode, timeframe=timeframe)
    params.validate_features(cfg.features)
    device = DeviceSelector().resolve()
    logger.info(DeviceSelector().summary("mfd.eval"))

    bundle = load_bundle(cfg)
    years = _label_years(bundle.idx, dates=bundle.panel.dates, lookback=cfg.lookback, horizon=cfg.horizon)
    splits = _rolling_splits(cfg, years)

    from transformer.core.model.groups import feature_order, group_lists

    if tuple(cfg.features) != tuple(feature_order(False)):
        raise ValueError("Config features must exactly match FEATURE_ORDER for view masking.")

    p_feats, m_feats, v_feats, l_feats, t_feats = group_lists(False)
    p_end = len(p_feats)
    m_end = p_end + len(m_feats)
    v_end = m_end + len(v_feats)
    l_end = v_end + len(l_feats)
    t_end = l_end + len(t_feats)
    n_feat = t_end

    keep_full = np.ones(n_feat, dtype=np.float32)
    keep_price_mom = np.zeros(n_feat, dtype=np.float32)
    keep_price_mom[:m_end] = 1.0
    keep_vol_liq = np.zeros(n_feat, dtype=np.float32)
    keep_vol_liq[m_end:l_end] = 1.0
    keep_tech = np.zeros(n_feat, dtype=np.float32)
    keep_tech[l_end:t_end] = 1.0

    view_masks = {
        "score_full": keep_full,
        "score_price_mom": keep_price_mom,
        "score_vol_liq": keep_vol_liq,
        "score_tech": keep_tech,
    }

    run_name = build_name(cfg.mode, cfg.rolling_train_years, cfg.rolling_test_years)
    out_root = Path(out) if out is not None else Path(cfg.output_dir)
    out_root = out_root / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    all_scores: dict[str, list[pd.DataFrame]] = {k: [] for k in view_masks}
    tickers = pd.Index(bundle.panel.assets.astype(str), name="ticker")

    for tr_years, te_years in splits:
        split_tag = f"{te_years[0]}" if len(te_years) == 1 else f"{te_years[0]}_{te_years[-1]}"
        ckpt = Path(cfg.checkpoint_dir) / run_name / split_tag / "checkpoint0.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for split {split_tag}: {ckpt}")

        panel = bundle.panel
        if cfg.norm == "asset" and str(cfg.norm_scope).lower() == "split":
            panel = asset_norm_split(panel, features=cfg.features, years=tr_years)
        ds = StockDataset(panel, bundle.idx, lookback=cfg.lookback)

        idx_all = np.arange(len(ds))
        test_mask = np.isin(years, np.array(te_years, dtype=int))
        test_pre = int(test_mask.sum())
        univ_ok = _sample_univ_mask(
            bundle.idx,
            panel=panel,
            lookback=cfg.lookback,
            path=cfg.universe_path,
            align_to="base",
        )
        test_mask &= univ_ok
        logger.info("univ filter: test=%d->%d", test_pre, int(test_mask.sum()))
        test_idx = idx_all[test_mask]

        test_dates = pd.DatetimeIndex(bundle.idx.dates[test_mask])
        year_dates = pd.DatetimeIndex(test_dates.unique()).sort_values()
        date_pos = {d: i for i, d in enumerate(year_dates)}

        grids = {name: np.full((len(year_dates), len(tickers)), np.nan, dtype=np.float32) for name in view_masks}

        test_ds = torch.utils.data.Subset(ds, test_idx)
        test_loader: DataLoader = torch.utils.data.DataLoader(
            test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0
        )

        sample = next(iter(test_loader))["input"]
        model = Transformer(
            n_feat=int(sample.shape[-1]),
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            n_layers=cfg.n_layers,
            d_ff=cfg.d_ff,
            drop=cfg.drop,
            n_class=2,
            max_len=int(cfg.lookback + 100),
            use_bm=False,
        )
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        model = model.to(device)

        ticker_pos = {t: i for i, t in enumerate(tickers)}
        masks_t = {k: torch.tensor(v, device=device, dtype=torch.float32).view(1, 1, -1) for k, v in view_masks.items()}

        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"eval[{split_tag}]", leave=False):
                x = batch["input"].to(device=device, dtype=torch.float32)
                bs = int(x.size(0))
                dates_b = pd.to_datetime(list(batch["date"]))
                assets_b = list(batch["asset"])

                for name, m in masks_t.items():
                    x_view = x * m
                    logits = model(x_view)
                    p_up = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                    g = grids[name]
                    for i in range(bs):
                        d = pd.Timestamp(dates_b[i])
                        r = date_pos.get(d)
                        c = ticker_pos.get(str(assets_b[i]))
                        if r is None or c is None:
                            continue
                        g[r, c] = float(p_up[i])

        year_dir = out_root / split_tag
        year_dir.mkdir(parents=True, exist_ok=True)
        for name, grid in grids.items():
            df = pd.DataFrame(grid, index=year_dates, columns=tickers)
            df.to_parquet(year_dir / f"{name}.parquet")
            all_scores[name].append(df)
        logger.info("Saved scores for test=%s to %s", split_tag, year_dir)

    out_paths = []
    for name, frames in all_scores.items():
        full = pd.concat(frames).sort_index() if frames else pd.DataFrame(index=pd.DatetimeIndex([]), columns=tickers)
        path = out_root / f"{name}.parquet"
        full.to_parquet(path)
        out_paths.append(path)
        logger.info("Saved merged %s to %s", name, path)

    return out_paths[0] if out_paths else (out_root / "score_full.parquet")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate(mode="TEST", timeframe="MEDIUM")
