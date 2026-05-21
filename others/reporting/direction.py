from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, unique
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from root import TFT_ARTIFACTS_DIR
from tft.core.model import TFTClassifier
from tft.core.params import TFTParams, build_name
from tft.core.utils import DeviceSelector
from tft.datas.io import asset_norm_split, read_close
from tft.datas.pipeline import Bundle, StockDataset, load_bundle
from tft.scripts.evaluate import _label_years, _rolling_splits, _sample_univ_mask

logger = logging.getLogger(__name__)


@unique
class VType(str, Enum):
    OBS = "obs"
    KP = "kp"
    KF = "kf"


@unique
class RepOpt(str, Enum):
    REL = "rel"
    BOTH = "both"

    @classmethod
    def parse(cls, value: str | "RepOpt") -> "RepOpt":
        if isinstance(value, cls):
            return value
        return cls(str(value).strip().lower())


@dataclass(frozen=True)
class Var:
    t: VType
    i: int
    n: str


@dataclass(frozen=True)
class RepCfg:
    mode: str = "TEST"
    timeframe: str = "MEDIUM"
    config_path: Optional[Path] = None
    out: Optional[Path] = None
    max_splits: Optional[int] = None
    max_batches: Optional[int] = 2
    delta: float = 0.25
    min_delta: float = 1e-4
    top_k: int = 15
    opt: RepOpt = RepOpt.REL


@dataclass(frozen=True)
class RepPath:
    rel: Path
    pert: Path
    all: Path
    realized: Path | None = None


@dataclass
class RelStat:
    nf: int
    n: int = 0
    sx: np.ndarray = field(init=False)
    sx2: np.ndarray = field(init=False)
    sxy: np.ndarray = field(init=False)
    sy: float = 0.0
    sy2: float = 0.0

    def __post_init__(self) -> None:
        self.sx = np.zeros(self.nf, dtype=np.float64)
        self.sx2 = np.zeros(self.nf, dtype=np.float64)
        self.sxy = np.zeros(self.nf, dtype=np.float64)

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        if x.size == 0:
            return
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        x = np.asarray(x, dtype=np.float64)
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"x/y sample size mismatch: {x.shape[0]} != {y.shape[0]}")
        ok = np.isfinite(y)
        if x.ndim == 2:
            ok &= np.all(np.isfinite(x), axis=1)
        if not np.any(ok):
            return
        x = x[ok]
        y = y[ok]
        self.n += int(x.shape[0])
        self.sx += x.sum(axis=0)
        self.sx2 += (x * x).sum(axis=0)
        self.sxy += (x * y[:, None]).sum(axis=0)
        self.sy += float(y.sum())
        self.sy2 += float((y * y).sum())

    def frame(self, vars_: list[Var]) -> pd.DataFrame:
        n = max(int(self.n), 1)
        mx = self.sx / n
        my = self.sy / n
        vx = self.sx2 / n - mx * mx
        vy = self.sy2 / n - my * my
        cv = self.sxy / n - mx * my

        eps = 1e-12
        den = np.sqrt(np.clip(vx, eps, None) * max(vy, eps))
        corr = cv / den
        slope = cv / np.clip(vx, eps, None)

        corr = np.where(np.isfinite(corr), corr, 0.0)
        slope = np.where(np.isfinite(slope), slope, 0.0)

        return pd.DataFrame(
            {
                "feature": [v.n for v in vars_],
                "rel_corr": corr.astype(np.float64),
                "rel_slope": slope.astype(np.float64),
                "rel_abs": np.abs(corr).astype(np.float64),
                "rel_dir": np.where(slope >= 0.0, "+", "-"),
                "rel_n": int(self.n),
            }
        )


@dataclass
class PertStat:
    nf: int
    n: int = 0
    sd: np.ndarray = field(init=False)
    sd2: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.sd = np.zeros(self.nf, dtype=np.float64)
        self.sd2 = np.zeros(self.nf, dtype=np.float64)

    def add(self, d: np.ndarray) -> None:
        if d.size == 0:
            return
        d = np.asarray(d, dtype=np.float64)
        self.n += int(d.shape[0])
        self.sd += d.sum(axis=0)
        self.sd2 += (d * d).sum(axis=0)

    def frame(self, vars_: list[Var]) -> pd.DataFrame:
        n = max(int(self.n), 1)
        mu = self.sd / n
        ex2 = self.sd2 / n
        var = np.clip(ex2 - mu * mu, 0.0, None)
        std = np.sqrt(var)
        se = std / np.sqrt(max(n, 1))
        t = mu / np.where(se > 0.0, se, np.inf)
        t = np.where(np.isfinite(t), t, 0.0)

        return pd.DataFrame(
            {
                "feature": [v.n for v in vars_],
                "pert_eff": mu.astype(np.float64),
                "pert_std": std.astype(np.float64),
                "pert_t": t.astype(np.float64),
                "pert_abs": np.abs(mu).astype(np.float64),
                "pert_dir": np.where(mu >= 0.0, "+", "-"),
                "pert_n": int(self.n),
            }
        )

    @staticmethod
    def empty_frame(vars_: list[Var]) -> pd.DataFrame:
        n = len(vars_)
        return pd.DataFrame(
            {
                "feature": [v.n for v in vars_],
                "pert_eff": np.zeros(n, dtype=np.float64),
                "pert_std": np.zeros(n, dtype=np.float64),
                "pert_t": np.zeros(n, dtype=np.float64),
                "pert_abs": np.zeros(n, dtype=np.float64),
                "pert_dir": np.array(["+"] * n, dtype=object),
                "pert_n": 0,
            }
        )


class ReportRunner:
    def __init__(self, cfg: RepCfg):
        self.rc = cfg
        self.pp = TFTParams(config_path=cfg.config_path)
        self.cf = self.pp.get_config(mode=cfg.mode, timeframe=cfg.timeframe)
        self.pp.validate_features(self.cf.observed_features, self.cf.known_features)
        self.dv = DeviceSelector().resolve()
        logger.info(DeviceSelector().summary("direction.report"))

        self.bd = load_bundle(self.cf)
        self.yr = _label_years(self.bd.idx, dates=self.bd.panel.dates, lookback=self.cf.lookback, horizon=self.cf.horizon)
        self.sp = _rolling_splits(self.cf, self.yr)
        if cfg.max_splits is not None:
            self.sp = self.sp[: int(cfg.max_splits)]

        self.rn = build_name(
            self.cf.mode,
            self.cf.rolling_train_years,
            self.cf.rolling_test_years,
            lookback=self.cf.lookback,
            horizon=self.cf.horizon,
        )
        default_out = TFT_ARTIFACTS_DIR / "out"
        out_root = Path(cfg.out) if cfg.out is not None else Path(self.cf.output_dir or default_out)
        self.rep = out_root / self.rn / "report"
        self.rep.mkdir(parents=True, exist_ok=True)

        self.vs = self._make_vars()
        self.rel = RelStat(len(self.vs))  # x vs p_up
        self.rel_realized = RelStat(len(self.vs))  # x vs realized forward return
        self.per = PertStat(len(self.vs))
        self.do_pert = self.rc.opt == RepOpt.BOTH
        self.ret_fwd = self._forward_return_frame()

    def _make_vars(self) -> list[Var]:
        obs = [Var(VType.OBS, i, str(n)) for i, n in enumerate(self.cf.observed_features)]
        kn = list(self.bd.known_names)
        kp = [Var(VType.KP, i, f"kp_{n}") for i, n in enumerate(kn)]
        kf = [Var(VType.KF, i, f"kf_{n}") for i, n in enumerate(kn)]
        return obs + kp + kf

    def _forward_return_frame(self) -> pd.DataFrame:
        close_df = read_close(assets=self.bd.panel.assets)
        close = close_df.xs("close", level=0, axis=1) if isinstance(close_df.columns, pd.MultiIndex) else close_df
        close = close.reindex(index=self.bd.panel.dates, columns=self.bd.panel.assets.astype(str))
        ret = close.shift(-int(self.cf.horizon)).divide(close).subtract(1.0)
        return ret.astype(np.float64, copy=False)

    def _ret_from_batch(self, batch) -> np.ndarray:
        dates = pd.to_datetime(list(batch["date"]))
        assets = [str(a) for a in list(batch["asset"])]
        out = np.full(len(assets), np.nan, dtype=np.float64)
        for i, (d, a) in enumerate(zip(dates, assets)):
            ts = pd.Timestamp(d)
            if ts in self.ret_fwd.index and a in self.ret_fwd.columns:
                v = self.ret_fwd.at[ts, a]
                if pd.notna(v):
                    out[i] = float(v)
        return out

    def _bundle(self, train_years: list[int]) -> Bundle:
        if self.cf.norm == "asset" and str(self.cf.norm_scope).lower() == "split":
            pn = asset_norm_split(self.bd.panel, features=self.cf.observed_features, years=train_years)
            return Bundle(
                panel=pn,
                idx=self.bd.idx,
                known=self.bd.known,
                known_names=self.bd.known_names,
                sector_codes=self.bd.sector_codes,
                sector_levels=self.bd.sector_levels,
                sector_cardinalities=self.bd.sector_cardinalities,
            )
        return self.bd

    def _test_idx(self, panel, test_years: list[int]) -> np.ndarray:
        idx_all = np.arange(len(self.bd.idx.targets))
        m = np.isin(self.yr, np.array(test_years, dtype=int))
        u = _sample_univ_mask(
            self.bd.idx,
            panel=panel,
            lookback=self.cf.lookback,
            path=self.cf.universe_path,
            align_to="base",
        )
        m &= u
        return idx_all[m]

    def _loader(self, bundle: Bundle, test_idx: np.ndarray) -> DataLoader:
        ds = StockDataset(bundle, lookback=self.cf.lookback, horizon=self.cf.horizon)
        sub = torch.utils.data.Subset(ds, test_idx)
        return torch.utils.data.DataLoader(sub, batch_size=self.cf.batch_size, shuffle=False, num_workers=0)

    def _model(self, bundle: Bundle, sample, ckpt: Path) -> TFTClassifier:
        sec = tuple(int(x) for x in bundle.sector_cardinalities)
        md = TFTClassifier(
            n_observed_feat=int(sample["x_past_observed"].shape[-1]),
            n_known_feat=int(sample["x_known_past"].shape[-1]),
            n_assets=int(len(bundle.panel.assets)),
            d_model=self.cf.d_model,
            nhead=self.cf.nhead,
            n_layers=self.cf.n_layers,
            d_ff=self.cf.d_ff,
            drop=self.cf.drop,
            n_class=2,
            max_len=int(self.cf.lookback + self.cf.horizon + 100),
            use_bm=False,
            sector_cardinalities=sec if sec else None,
        )
        st = torch.load(ckpt, map_location="cpu")
        md.load_state_dict(st)
        md.eval()
        return md.to(self.dv)

    def _prob(
        self,
        model: TFTClassifier,
        x_obs: torch.Tensor,
        x_kp: torch.Tensor,
        x_kf: torch.Tensor,
        x_v: torch.Tensor,
        aid: torch.Tensor,
        sid: Optional[torch.Tensor],
    ) -> np.ndarray:
        out = model(
            x_past_observed=x_obs,
            x_known_past=x_kp,
            x_known_future=x_kf,
            x_past_valid=x_v,
            asset_id=aid,
            sector_id=sid,
        ).logits[:, -1, :]
        p = torch.softmax(out, dim=1)[:, 1]
        return p.detach().cpu().numpy().astype(np.float64, copy=False)

    @staticmethod
    def _feat(x_obs: torch.Tensor, x_kp: torch.Tensor, x_kf: torch.Tensor) -> np.ndarray:
        a = x_obs[:, -1, :].detach().cpu().numpy()
        b = x_kp[:, -1, :].detach().cpu().numpy()
        c = x_kf.mean(dim=1).detach().cpu().numpy()
        return np.concatenate([a, b, c], axis=1).astype(np.float64, copy=False)

    def _delta(self, x: np.ndarray) -> np.ndarray:
        sd = np.nanstd(np.asarray(x, dtype=np.float64), axis=0)
        d = np.maximum(self.rc.min_delta, self.rc.delta * sd)
        return d.astype(np.float64, copy=False)

    def _pert(
        self,
        model: TFTClassifier,
        x_obs: torch.Tensor,
        x_kp: torch.Tensor,
        x_kf: torch.Tensor,
        x_v: torch.Tensor,
        aid: torch.Tensor,
        sid: Optional[torch.Tensor],
        x: np.ndarray,
    ) -> np.ndarray:
        b = int(x.shape[0])
        f = int(len(self.vs))
        d = self._delta(x)
        out = np.zeros((b, f), dtype=np.float64)

        for j, v in enumerate(self.vs):
            z = float(d[j])
            if v.t == VType.OBS:
                p1 = x_obs.clone()
                p2 = x_obs.clone()
                p1[:, :, v.i] = p1[:, :, v.i] + z
                p2[:, :, v.i] = p2[:, :, v.i] - z
                up = self._prob(model, p1, x_kp, x_kf, x_v, aid, sid)
                dn = self._prob(model, p2, x_kp, x_kf, x_v, aid, sid)
            elif v.t == VType.KP:
                p1 = x_kp.clone()
                p2 = x_kp.clone()
                p1[:, :, v.i] = p1[:, :, v.i] + z
                p2[:, :, v.i] = p2[:, :, v.i] - z
                up = self._prob(model, x_obs, p1, x_kf, x_v, aid, sid)
                dn = self._prob(model, x_obs, p2, x_kf, x_v, aid, sid)
            else:
                p1 = x_kf.clone()
                p2 = x_kf.clone()
                p1[:, :, v.i] = p1[:, :, v.i] + z
                p2[:, :, v.i] = p2[:, :, v.i] - z
                up = self._prob(model, x_obs, x_kp, p1, x_v, aid, sid)
                dn = self._prob(model, x_obs, x_kp, p2, x_v, aid, sid)
            out[:, j] = (up - dn) / 2.0
        return out

    def _run_split(self, train_years: list[int], test_years: list[int]) -> None:
        tag = f"{test_years[0]}" if len(test_years) == 1 else f"{test_years[0]}_{test_years[-1]}"
        ck = Path(self.cf.checkpoint_dir) / self.rn / tag / "checkpoint0.pth"
        if not ck.exists():
            raise FileNotFoundError(f"Missing checkpoint for split {tag}: {ck}")

        bd = self._bundle(train_years)
        te = self._test_idx(bd.panel, test_years)
        if te.size == 0:
            return
        ld = self._loader(bd, te)
        sample = next(iter(ld))
        md = self._model(bd, sample, ck)

        with torch.no_grad():
            for bi, bt in enumerate(tqdm(ld, desc=f"report[{tag}]", leave=False)):
                if self.rc.max_batches is not None and bi >= int(self.rc.max_batches):
                    break
                x_obs = bt["x_past_observed"].to(device=self.dv, dtype=torch.float32)
                x_kp = bt["x_known_past"].to(device=self.dv, dtype=torch.float32)
                x_kf = bt["x_known_future"].to(device=self.dv, dtype=torch.float32)
                x_v = bt["x_past_valid"].to(device=self.dv, dtype=torch.bool)
                aid = bt["asset_id"].to(device=self.dv, dtype=torch.long)
                sid = bt["sector_id"].to(device=self.dv, dtype=torch.long) if "sector_id" in bt else None

                p = self._prob(md, x_obs, x_kp, x_kf, x_v, aid, sid)
                x = self._feat(x_obs, x_kp, x_kf)
                self.rel.add(x, p)
                r = self._ret_from_batch(bt)
                self.rel_realized.add(x, r)
                if self.do_pert:
                    q = self._pert(md, x_obs, x_kp, x_kf, x_v, aid, sid, x)
                    self.per.add(q)

    def run(self) -> RepPath:
        for tr, te in self.sp:
            self._run_split(tr, te)

        dr = self.rel.frame(self.vs)
        dr_realized = self.rel_realized.frame(self.vs).rename(
            columns={
                "rel_corr": "ret20_corr",
                "rel_slope": "ret20_slope",
                "rel_abs": "ret20_abs",
                "rel_dir": "ret20_dir",
                "rel_n": "ret20_n",
            }
        )
        dp = self.per.frame(self.vs) if self.do_pert else PertStat.empty_frame(self.vs)
        df = dr.merge(dp, on="feature", how="inner").merge(dr_realized, on="feature", how="left")
        df["same_dir"] = (df["rel_dir"] == df["pert_dir"]) if self.do_pert else pd.Series(pd.NA, index=df.index, dtype="boolean")

        p_rel = self.rep / "dir_rel.parquet"
        p_realized = self.rep / "dir_realized.parquet"
        p_pert = self.rep / "dir_pert.parquet"
        p_all = self.rep / "dir_all.parquet"
        dr.to_parquet(p_rel)
        dr_realized.to_parquet(p_realized)
        dp.to_parquet(p_pert)
        df.to_parquet(p_all)
        logger.info("Saved direction report to %s", p_all)
        return RepPath(rel=p_rel, pert=p_pert, all=p_all, realized=p_realized)


def run_report(
    *,
    mode: str = "TEST",
    timeframe: str = "MEDIUM",
    config_path: Optional[Path] = None,
    out: Optional[Path] = None,
    max_splits: Optional[int] = None,
    max_batches: Optional[int] = 2,
    delta: float = 0.25,
    min_delta: float = 1e-4,
    top_k: int = 15,
    opt: str | RepOpt = RepOpt.REL,
) -> RepPath:
    rc = RepCfg(
        mode=mode,
        timeframe=timeframe,
        config_path=config_path,
        out=out,
        max_splits=max_splits,
        max_batches=max_batches,
        delta=delta,
        min_delta=min_delta,
        top_k=top_k,
        opt=RepOpt.parse(opt),
    )
    return ReportRunner(rc).run()


# Backward-compat alias used by older callers.
DirRun = ReportRunner
