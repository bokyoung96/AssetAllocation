from __future__ import annotations

from dataclasses import dataclass, field
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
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


@dataclass
class DateAgg:
    sums: dict[pd.Timestamp, np.ndarray] = field(default_factory=dict)
    counts: dict[pd.Timestamp, int] = field(default_factory=dict)

    def add(self, date: pd.Timestamp, vec: np.ndarray) -> None:
        key = pd.Timestamp(date)
        val = np.asarray(vec, dtype=np.float64)
        if key in self.sums:
            self.sums[key] = self.sums[key] + val
            self.counts[key] += 1
        else:
            self.sums[key] = val.copy()
            self.counts[key] = 1

    def merge(self, other: "DateAgg") -> None:
        for key, vec in other.sums.items():
            if key in self.sums:
                self.sums[key] = self.sums[key] + vec
                self.counts[key] += int(other.counts[key])
            else:
                self.sums[key] = vec.copy()
                self.counts[key] = int(other.counts[key])

    def mean_frame(self, *, cols: list[str]) -> pd.DataFrame:
        if not self.sums:
            return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"))
        keys = sorted(self.sums.keys())
        rows = [self.sums[k] / float(self.counts[k]) for k in keys]
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(keys), columns=cols)
        df.index.name = "date"
        return df

    def count_frame(self) -> pd.DataFrame:
        if not self.counts:
            return pd.DataFrame(columns=["count"], index=pd.DatetimeIndex([], name="date"))
        keys = sorted(self.counts.keys())
        vals = [int(self.counts[k]) for k in keys]
        df = pd.DataFrame({"count": vals}, index=pd.DatetimeIndex(keys))
        df.index.name = "date"
        return df


@dataclass
class InterpretAgg:
    past_sum: Optional[np.ndarray] = None
    future_sum: Optional[np.ndarray] = None
    attn_sum: Optional[np.ndarray] = None
    past_den: int = 0
    future_den: int = 0
    attn_den: int = 0
    past_date: DateAgg = field(default_factory=DateAgg)
    future_date: DateAgg = field(default_factory=DateAgg)
    attn_date: DateAgg = field(default_factory=DateAgg)

    def add(self, *, out, dates: list[pd.Timestamp]) -> None:
        if out.past_weights is None or out.future_weights is None or out.attention is None:
            return

        past = out.past_weights.detach().cpu()
        future = out.future_weights.detach().cpu()
        attn = out.attention[:, -1, :].detach().cpu()

        p_sum = past.sum(dim=(0, 1)).numpy().astype(np.float64, copy=False)
        f_sum = future.sum(dim=(0, 1)).numpy().astype(np.float64, copy=False)
        a_sum = attn.sum(dim=0).numpy().astype(np.float64, copy=False)

        if self.past_sum is None:
            self.past_sum = np.zeros_like(p_sum, dtype=np.float64)
        if self.future_sum is None:
            self.future_sum = np.zeros_like(f_sum, dtype=np.float64)
        if self.attn_sum is None:
            self.attn_sum = np.zeros_like(a_sum, dtype=np.float64)

        self.past_sum += p_sum
        self.future_sum += f_sum
        self.attn_sum += a_sum

        self.past_den += int(past.shape[0] * past.shape[1])
        self.future_den += int(future.shape[0] * future.shape[1])
        self.attn_den += int(attn.shape[0])

        past_by_sample = past.mean(dim=1).numpy().astype(np.float64, copy=False)
        future_by_sample = future.mean(dim=1).numpy().astype(np.float64, copy=False)
        attn_by_sample = attn.numpy().astype(np.float64, copy=False)

        for i, d in enumerate(dates):
            self.past_date.add(d, past_by_sample[i])
            self.future_date.add(d, future_by_sample[i])
            self.attn_date.add(d, attn_by_sample[i])

    def merge(self, other: "InterpretAgg") -> None:
        if other.past_sum is not None:
            if self.past_sum is None:
                self.past_sum = np.zeros_like(other.past_sum, dtype=np.float64)
            self.past_sum += other.past_sum
            self.past_den += int(other.past_den)
        if other.future_sum is not None:
            if self.future_sum is None:
                self.future_sum = np.zeros_like(other.future_sum, dtype=np.float64)
            self.future_sum += other.future_sum
            self.future_den += int(other.future_den)
        if other.attn_sum is not None:
            if self.attn_sum is None:
                self.attn_sum = np.zeros_like(other.attn_sum, dtype=np.float64)
            self.attn_sum += other.attn_sum
            self.attn_den += int(other.attn_den)

        self.past_date.merge(other.past_date)
        self.future_date.merge(other.future_date)
        self.attn_date.merge(other.attn_date)

    def has_data(self) -> bool:
        return (
            self.past_sum is not None
            and self.future_sum is not None
            and self.attn_sum is not None
            and self.past_den > 0
            and self.future_den > 0
            and self.attn_den > 0
        )

    def mean_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.has_data():
            raise ValueError("No interpretation data.")
        past_mean = self.past_sum / float(self.past_den)
        future_mean = self.future_sum / float(self.future_den)
        attn_mean = self.attn_sum / float(self.attn_den)
        return past_mean, future_mean, attn_mean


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
    out = []
    for start in range(0, len(uniq) - tr - te + 1, st):
        train_years = uniq[start : start + tr]
        test_years = uniq[start + tr : start + tr + te]
        out.append((train_years, test_years))
    if not out:
        raise ValueError("Not enough years for rolling split.")
    return out


def _save_interpret(
    *,
    out_dir: Path,
    agg: InterpretAgg,
    past_names: list[str],
    future_names: list[str],
    lookback: int,
) -> None:
    if not agg.has_data():
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    past_mean, future_mean, attn_mean = agg.mean_arrays()
    lags = [f"lag_{lookback - i}" for i in range(int(lookback))]

    pd.DataFrame({"feature": past_names, "weight": past_mean.astype(np.float64)}).to_parquet(
        out_dir / "past_vsn_mean.parquet"
    )
    pd.DataFrame({"feature": future_names, "weight": future_mean.astype(np.float64)}).to_parquet(
        out_dir / "future_vsn_mean.parquet"
    )
    pd.DataFrame({"lag": lags, "weight": attn_mean.astype(np.float64)}).to_parquet(
        out_dir / "attention_mean.parquet"
    )

    past_by_date = agg.past_date.mean_frame(cols=past_names)
    future_by_date = agg.future_date.mean_frame(cols=future_names)
    attn_by_date = agg.attn_date.mean_frame(cols=lags)
    count_by_date = agg.past_date.count_frame()

    past_by_date.to_parquet(out_dir / "past_vsn_by_date.parquet")
    future_by_date.to_parquet(out_dir / "future_vsn_by_date.parquet")
    attn_by_date.to_parquet(out_dir / "attention_by_date.parquet")
    count_by_date.to_parquet(out_dir / "sample_count_by_date.parquet")


def evaluate(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    out: Optional[Path] = None,
    max_splits: Optional[int] = None,
    max_batches: Optional[int] = None,
    save_interpret: bool = True,
) -> Path:
    params = TFTParams(config_path=config_path)
    cfg = params.get_config(mode=mode, timeframe=timeframe)
    params.validate_features(cfg.observed_features, cfg.known_features)
    device = DeviceSelector().resolve()
    logger.info(DeviceSelector().summary("tft.eval"))

    bundle = load_bundle(cfg)
    years = _label_years(bundle.idx, dates=bundle.panel.dates, lookback=cfg.lookback, horizon=cfg.horizon)
    splits = _rolling_splits(cfg, years)
    if max_splits is not None:
        splits = splits[: int(max_splits)]

    run_name = build_name(
        cfg.mode,
        cfg.rolling_train_years,
        cfg.rolling_test_years,
        lookback=cfg.lookback,
        horizon=cfg.horizon,
    )
    out_root = Path(out) if out is not None else Path(cfg.output_dir)
    out_root = out_root / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    all_scores: list[pd.DataFrame] = []
    tickers = pd.Index(bundle.panel.assets.astype(str), name="ticker")
    obs_names = list(cfg.observed_features)
    known_names = list(bundle.known_names)
    past_names = obs_names + [f"known_{n}" for n in known_names]
    future_names = [f"known_{n}" for n in known_names]
    run_interp = InterpretAgg()

    for tr_years, te_years in splits:
        split_tag = f"{te_years[0]}" if len(te_years) == 1 else f"{te_years[0]}_{te_years[-1]}"
        ckpt = Path(cfg.checkpoint_dir) / run_name / split_tag / "checkpoint0.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint for split {split_tag}: {ckpt}")

        panel = bundle.panel
        if cfg.norm == "asset" and str(cfg.norm_scope).lower() == "split":
            panel = asset_norm_split(panel, features=cfg.observed_features, years=tr_years)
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
        grid = np.full((len(year_dates), len(tickers)), np.nan, dtype=np.float32)

        test_ds = torch.utils.data.Subset(ds, test_idx)
        test_loader: DataLoader = torch.utils.data.DataLoader(
            test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0
        )

        sample = next(iter(test_loader))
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
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        model = model.to(device)

        ticker_pos = {t: i for i, t in enumerate(tickers)}
        split_interp = InterpretAgg()
        with torch.no_grad():
            for bi, batch in enumerate(tqdm(test_loader, desc=f"eval[{split_tag}]", leave=False)):
                if max_batches is not None and bi >= int(max_batches):
                    break
                x_obs = batch["x_past_observed"].to(device=device, dtype=torch.float32)
                x_k_past = batch["x_known_past"].to(device=device, dtype=torch.float32)
                x_k_fut = batch["x_known_future"].to(device=device, dtype=torch.float32)
                x_valid = batch["x_past_valid"].to(device=device, dtype=torch.bool)
                asset_id = batch["asset_id"].to(device=device, dtype=torch.long)
                sector_id = batch["sector_id"].to(device=device, dtype=torch.long) if "sector_id" in batch else None
                bs = int(x_obs.size(0))
                dates_b = pd.to_datetime(list(batch["date"]))
                assets_b = list(batch["asset"])
                out = model(
                    x_past_observed=x_obs,
                    x_known_past=x_k_past,
                    x_known_future=x_k_fut,
                    x_past_valid=x_valid,
                    asset_id=asset_id,
                    sector_id=sector_id,
                    return_interpret=bool(save_interpret),
                )
                logits_last = out.logits[:, -1, :]
                p_up = torch.softmax(logits_last, dim=1)[:, 1].detach().cpu().numpy()

                for i in range(bs):
                    d = pd.Timestamp(dates_b[i])
                    r = date_pos.get(d)
                    c = ticker_pos.get(str(assets_b[i]))
                    if r is None or c is None:
                        continue
                    grid[r, c] = float(p_up[i])

                if save_interpret:
                    split_interp.add(out=out, dates=[pd.Timestamp(x) for x in dates_b])

        year_dir = out_root / split_tag
        year_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(grid, index=year_dates, columns=tickers)
        df.to_parquet(year_dir / "score_full.parquet")

        if save_interpret and split_interp.has_data():
            _save_interpret(
                out_dir=year_dir / "interpret",
                agg=split_interp,
                past_names=past_names,
                future_names=future_names,
                lookback=int(cfg.lookback),
            )
            run_interp.merge(split_interp)

        all_scores.append(df)
        logger.info("Saved scores for test=%s to %s", split_tag, year_dir)

    full = pd.concat(all_scores).sort_index() if all_scores else pd.DataFrame(index=pd.DatetimeIndex([]), columns=tickers)
    path = out_root / "score_full.parquet"
    full.to_parquet(path)
    if save_interpret and run_interp.has_data():
        _save_interpret(
            out_dir=out_root / "interpret",
            agg=run_interp,
            past_names=past_names,
            future_names=future_names,
            lookback=int(cfg.lookback),
        )
        logger.info("Saved merged interpretation to %s", out_root / "interpret")
    logger.info("Saved merged score_full to %s", path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    evaluate(mode="TEST", timeframe="MEDIUM")
