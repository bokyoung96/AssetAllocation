from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

TFT_DIR = Path(__file__).resolve().parents[1]
GRADS_DIR = TFT_DIR.parent
if str(GRADS_DIR) not in sys.path:
    sys.path.insert(0, str(GRADS_DIR))

from root import UNIVERSE_PARQUET

from tft.core.model import TFTClassifier
from tft.core.params import TFTConfig, TFTParams, build_name
from tft.core.utils import DeviceSelector
from tft.datas.io import asset_norm_split
from tft.datas.pipeline import Bundle, StockDataset, load_bundle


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
    uni = uni.astype(bool)
    uni = uni.reindex(index=panel.dates, columns=panel.assets.astype(str), fill_value=False)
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


def _rolling_splits(cfg: TFTConfig, years: np.ndarray) -> list[tuple[list[int], list[int]]]:
    uniq = sorted({int(y) for y in years})
    tr = int(cfg.rolling_train_years)
    te = int(cfg.rolling_test_years)
    st = int(cfg.rolling_step_years)
    if tr <= 0 or te <= 0 or st <= 0:
        raise ValueError("rolling years must be positive.")
    out = []
    for start in range(0, len(uniq) - tr - te + 1, st):
        train_years = uniq[start : start + tr]
        test_years = uniq[start + tr : start + tr + te]
        out.append((train_years, test_years))
    if not out:
        raise ValueError("Not enough years for rolling split.")
    return out


def _train_one(
    cfg: TFTConfig,
    *,
    bundle,
    train_years: list[int],
    test_years: list[int],
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> Path:
    device = DeviceSelector().resolve()
    logger.info(DeviceSelector().summary("tft.train"))

    panel = bundle.panel
    years = _label_years(bundle.idx, dates=panel.dates, lookback=cfg.lookback, horizon=cfg.horizon)
    idx = np.arange(len(bundle.idx.targets))
    train_mask = np.isin(years, np.array(train_years, dtype=int))
    test_mask = np.isin(years, np.array(test_years, dtype=int))
    train_pre = int(train_mask.sum())
    test_pre = int(test_mask.sum())

    univ_ok = _sample_univ_mask(
        bundle.idx,
        panel=panel,
        lookback=cfg.lookback,
        path=cfg.universe_path,
        align_to="base",
    )
    train_mask &= univ_ok
    test_mask &= univ_ok
    logger.info(
        "univ filter: train=%d->%d test=%d->%d",
        train_pre,
        int(train_mask.sum()),
        test_pre,
        int(test_mask.sum()),
    )

    train_idx = idx[train_mask]
    test_idx = idx[test_mask]
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("Empty train/test split; check rolling years.")

    if cfg.norm == "asset" and str(cfg.norm_scope).lower() == "split":
        panel = asset_norm_split(panel, features=cfg.observed_features, years=train_years)
        bundle_use = Bundle(
            panel=panel,
            idx=bundle.idx,
            known=bundle.known,
            known_names=bundle.known_names,
            sector_codes=bundle.sector_codes,
            sector_levels=bundle.sector_levels,
            sector_cardinalities=bundle.sector_cardinalities,
        )
    else:
        bundle_use = bundle
    ds = StockDataset(bundle_use, lookback=cfg.lookback, horizon=cfg.horizon)

    train_ds = torch.utils.data.Subset(ds, train_idx)
    test_ds = torch.utils.data.Subset(ds, test_idx)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    y_all = bundle.idx.targets
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]
    train_pos = float((y_train > 0.5).mean()) if y_train.size else float("nan")
    test_pos = float((y_test > 0.5).mean()) if y_test.size else float("nan")
    logger.info(
        "split sizes train=%d test=%d pos_rate train=%.3f test=%.3f",
        int(train_idx.size),
        int(test_idx.size),
        train_pos,
        test_pos,
    )

    sample = next(iter(train_loader))
    sector_cardinalities = tuple(int(x) for x in bundle_use.sector_cardinalities)
    model = TFTClassifier(
        n_observed_feat=int(sample["x_past_observed"].shape[-1]),
        n_known_feat=int(sample["x_known_past"].shape[-1]),
        n_assets=int(len(bundle.panel.assets)),
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        drop=cfg.drop,
        n_class=2,
        max_len=int(cfg.lookback + cfg.horizon + 100),
        use_bm=False,
        sector_cardinalities=sector_cardinalities if sector_cardinalities else None,
    )
    model = model.to(device)

    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=float(lr or cfg.lr))
    max_epoch = int(epochs or cfg.max_epoch)

    split_tag = f"{test_years[0]}" if len(test_years) == 1 else f"{test_years[0]}_{test_years[-1]}"
    run_name = build_name(
        cfg.mode,
        cfg.rolling_train_years,
        cfg.rolling_test_years,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
    )
    out_dir = Path(cfg.checkpoint_dir) / run_name / split_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "checkpoint0.pth"
    best_loss = float("inf")

    for ep in range(max_epoch):
        model.train()
        run_loss = 0.0
        run_correct = 0
        n = 0
        pbar = tqdm(train_loader, desc=f"train {ep+1}/{max_epoch}", leave=False)
        for bi, batch in enumerate(pbar):
            if max_train_batches is not None and bi >= int(max_train_batches):
                break
            x_obs = batch["x_past_observed"].to(device=device, dtype=torch.float32)
            x_k_past = batch["x_known_past"].to(device=device, dtype=torch.float32)
            x_k_fut = batch["x_known_future"].to(device=device, dtype=torch.float32)
            x_valid = batch["x_past_valid"].to(device=device, dtype=torch.bool)
            asset_id = batch["asset_id"].to(device=device, dtype=torch.long)
            sector_id = batch["sector_id"].to(device=device, dtype=torch.long) if "sector_id" in batch else None
            y = batch["label"].to(device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            logits = model(
                x_past_observed=x_obs,
                x_known_past=x_k_past,
                x_known_future=x_k_fut,
                x_past_valid=x_valid,
                asset_id=asset_id,
                sector_id=sector_id,
            ).logits[:, -1, :]
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            preds = torch.argmax(logits, dim=1)
            bs = int(x_obs.size(0))
            run_loss += float(loss.item()) * bs
            run_correct += int((preds == y).sum().item())
            n += bs
            pbar.set_postfix({"loss": float(loss.item())})
        train_loss = run_loss / max(n, 1)
        train_acc = run_correct / max(n, 1)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        vn = 0
        with torch.no_grad():
            for bi, batch in enumerate(tqdm(test_loader, desc=f"val {ep+1}/{max_epoch}", leave=False)):
                if max_val_batches is not None and bi >= int(max_val_batches):
                    break
                x_obs = batch["x_past_observed"].to(device=device, dtype=torch.float32)
                x_k_past = batch["x_known_past"].to(device=device, dtype=torch.float32)
                x_k_fut = batch["x_known_future"].to(device=device, dtype=torch.float32)
                x_valid = batch["x_past_valid"].to(device=device, dtype=torch.bool)
                asset_id = batch["asset_id"].to(device=device, dtype=torch.long)
                sector_id = batch["sector_id"].to(device=device, dtype=torch.long) if "sector_id" in batch else None
                y = batch["label"].to(device=device, dtype=torch.long)
                logits = model(
                    x_past_observed=x_obs,
                    x_known_past=x_k_past,
                    x_known_future=x_k_fut,
                    x_past_valid=x_valid,
                    asset_id=asset_id,
                    sector_id=sector_id,
                ).logits[:, -1, :]
                loss = crit(logits, y)
                preds = torch.argmax(logits, dim=1)
                bs = int(x_obs.size(0))
                val_loss += float(loss.item()) * bs
                val_correct += int((preds == y).sum().item())
                vn += bs
        val_loss = val_loss / max(vn, 1)
        val_acc = val_correct / max(vn, 1)
        logger.info(
            "epoch=%d train_loss=%.6f train_acc=%.4f val_loss=%.6f val_acc=%.4f",
            ep + 1,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_path)
            logger.info("saved best checkpoint to %s (val_loss=%.6f val_acc=%.4f)", best_path, best_loss, val_acc)

    return best_path


def train(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    epochs: Optional[int] = None,
    lr: Optional[float] = None,
    max_splits: Optional[int] = None,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
) -> list[Path]:
    params = TFTParams(config_path=config_path)
    cfg = params.get_config(mode=mode, timeframe=timeframe)
    params.validate_features(cfg.observed_features, cfg.known_features)

    bundle = load_bundle(cfg)
    years = _label_years(bundle.idx, dates=bundle.panel.dates, lookback=cfg.lookback, horizon=cfg.horizon)
    splits = _rolling_splits(cfg, years)
    if max_splits is not None:
        splits = splits[: int(max_splits)]

    out = []
    for tr_years, te_years in splits:
        logger.info("rolling train=%s test=%s", tr_years, te_years)
        out.append(
            _train_one(
                cfg,
                bundle=bundle,
                train_years=tr_years,
                test_years=te_years,
                epochs=epochs,
                lr=lr,
                max_train_batches=max_train_batches,
                max_val_batches=max_val_batches,
            )
        )
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(mode="TEST", timeframe="MEDIUM")
