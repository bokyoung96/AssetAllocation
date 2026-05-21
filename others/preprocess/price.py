from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from SP500.root import BM_PARQUET, DATA_DIR, FEATURES_PRICE_BM_PARQUET, FEATURES_PRICE_PARQUET, PRICE_PARQUET
from SP500.preprocess.features import FeatureCatalog
from SP500.preprocess.pipeline import BasePipeline
from SP500.preprocess.fe_price import DEFAULT_FEATURES, PRICE_CATALOG, build_bm_adjusted_features
from SP500.preprocess.tools import Tools


@dataclass(frozen=True, slots=True)
class PriceConfig:
    price_out: Path = PRICE_PARQUET
    features_out: Path = FEATURES_PRICE_PARQUET
    features_bm_out: Path = FEATURES_PRICE_BM_PARQUET
    chunk_rows: int | None = None


@dataclass(frozen=True, slots=True)
class PriceBundle:
    price: pd.DataFrame
    features: pd.DataFrame | None = None
    features_bm: pd.DataFrame | None = None


@dataclass(slots=True)
class FeatureBuilder:
    catalog: FeatureCatalog = field(default_factory=lambda: PRICE_CATALOG)

    def run(self, df: pd.DataFrame, *, names: Iterable[str] | None = None) -> pd.DataFrame:
        use_names = list(names) if names is not None else self.catalog.names
        feats = self.catalog.get(use_names)
        out = df.copy()
        for feat in feats:
            out = feat.run(out)
        return out


@dataclass(slots=True)
class PricePipeline(BasePipeline[PriceBundle]):
    tools: Tools = field(default_factory=Tools)
    data_dir: Path = DATA_DIR
    prefer_date: str | None = None
    config: PriceConfig = field(default_factory=PriceConfig)
    catalog: FeatureCatalog = field(default_factory=lambda: PRICE_CATALOG)
    log: logging.Logger = field(default_factory=lambda: logging.getLogger(__name__))

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.prefer_date = self.prefer_date.lstrip("_") if self.prefer_date else None

    def _drop_all_nan(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna(axis=1, how="all")

    def _resolve_latest(self, stem: str) -> Path:
        base_path = self.data_dir / f"{stem}.csv"
        if base_path.exists():
            return base_path

        cands = list(self.data_dir.glob(f"{stem}_*.csv"))
        ordered = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)

        if self.prefer_date:
            tagged = [p for p in ordered if p.stem[len(stem) + 1 :].startswith(self.prefer_date)]
            if tagged:
                return tagged[0]
        if ordered:
            return ordered[0]

        raise FileNotFoundError(f"CSV not found for stem '{stem}' under {self.data_dir}")

    def _load_panel_csv(self, path: Path) -> pd.DataFrame:
        df_raw = pd.read_csv(path, header=None, low_memory=False)

        ticker_row_idx = df_raw.index[df_raw[0] == "FSYM_TICKER_REGION_LOCAL"]
        if len(ticker_row_idx) == 0:
            tick_idx = 0
            raw_tickers = df_raw.iloc[0].tolist()[1:]
            data = df_raw.iloc[1:].copy()
        else:
            tick_idx = ticker_row_idx[0]
            raw_tickers = df_raw.loc[tick_idx].tolist()[1:]
            data = df_raw.iloc[tick_idx + 1 :].copy()

        valid_cols: list[tuple[int, str]] = []
        for idx, t in enumerate(raw_tickers, start=1):
            if pd.isna(t):
                continue
            s = str(t).strip()
            if not s or s == "#VALUE!":
                continue
            valid_cols.append((idx, s))

        date_num = pd.to_numeric(data.iloc[:, 0], errors="coerce")
        mask = ~pd.isna(date_num)
        data = data.loc[mask].copy()
        date_vals = date_num.loc[mask].astype("int64", copy=False)
        date_dt = pd.to_datetime(date_vals, unit="D", origin="1899-12-30")
        data.iloc[:, 0] = date_dt.values

        ncols = data.shape[1]
        keep_idx = [0] + [i for i, _ in valid_cols if i < ncols]
        cols = ["date"] + [t for i, t in valid_cols if i < ncols]
        data = data.iloc[:, keep_idx]
        data.columns = pd.Index(cols, dtype="object")
        data = data.set_index("date")
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.loc[:, ~data.columns.duplicated()]
        data = data.loc[:, [c for c in data.columns if c and c != "#VALUE!"]]
        data = data.dropna(axis=1, how="all")
        return self.tools.ensure_datetime_index(data)

    def _resolve_csv_path(self, stem: str) -> Path:
        return self._resolve_latest(stem)

    def _load_price_raw(self) -> dict[str, pd.DataFrame]:
        out = {
            "close": self._load_panel_csv(self._resolve_csv_path("Daily_close")),
            "open": self._load_panel_csv(self._resolve_csv_path("Daily_open")),
            "high": self._load_panel_csv(self._resolve_csv_path("Daily_high")),
            "low": self._load_panel_csv(self._resolve_csv_path("Daily_low")),
            "vol": self._load_panel_csv(self._resolve_csv_path("Daily_volume")),
            "tr": self._load_panel_csv(self._resolve_csv_path("Daily_tr_price")),
            "vwap": self._load_panel_csv(self._resolve_csv_path("Daily_VWAP")),
            "mcap": self._load_panel_csv(self._resolve_csv_path("Daily_MktCap")),
        }
        out["mcap"] = out["mcap"] * 1_000_000
        return out

    def _feature_source(self, df: pd.DataFrame, *, price_base: str) -> pd.DataFrame:
        if price_base == "close":
            return df
        if price_base != "tr":
            raise ValueError(f"Unsupported feature price_base: {price_base}")
        if ("tr" not in df.columns.get_level_values(0)) or ("close" not in df.columns.get_level_values(0)):
            raise ValueError("Cannot build features with price_base='tr' (missing close/tr)")
        out = df.copy()
        out[("close")] = df[("tr")]
        return out

    def _bm_returns(
        self,
        bm_df: pd.DataFrame,
        *,
        field: str = "close",
        symbol: str | None = None,
    ) -> pd.Series:
        if isinstance(bm_df.columns, pd.MultiIndex):
            if field in bm_df.columns.get_level_values(0):
                bm_field = bm_df[field]
            else:
                bm_field = bm_df.iloc[:, [0]]
        else:
            bm_field = bm_df

        if isinstance(bm_field, pd.DataFrame):
            if symbol is not None and str(symbol).strip():
                bm_symbol = str(symbol).strip()
                if bm_symbol not in bm_field.columns:
                    raise KeyError(f"Benchmark symbol {bm_symbol!r} not found in bm columns.")
                bm_series = bm_field[bm_symbol]
            elif bm_field.shape[1] == 1:
                bm_series = bm_field.iloc[:, 0]
            else:
                cols = [str(c) for c in bm_field.columns]
                raise ValueError(
                    "Benchmark field resolved to multiple symbols; pass bm_symbol. "
                    f"Available symbols: {cols}"
                )
        else:
            bm_series = bm_field
        return bm_series.pct_change(fill_method=None)

    def _load_bm_df(self, path: str | Path | None = None) -> pd.DataFrame:
        bm_path = Path(path) if path is not None else BM_PARQUET
        if not bm_path.exists():
            raise FileNotFoundError(f"Benchmark parquet not found at {bm_path}")
        df = pd.read_parquet(bm_path)
        if not isinstance(df.columns, pd.MultiIndex):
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
            if tuple_found:
                df = df.copy()
                df.columns = pd.MultiIndex.from_tuples(parsed)
        if not isinstance(df.index, pd.DatetimeIndex):
            df = df.copy()
            df.index = pd.to_datetime(df.index)
        return df

    def _common_cols(self, frames: dict[str, pd.DataFrame]) -> list[str]:
        cols = None
        for df in frames.values():
            df_cols = set(df.columns)
            cols = df_cols if cols is None else cols & df_cols
        return sorted(cols) if cols else []

    def _full_index(self, frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        indexes = [pd.DatetimeIndex(df.index) for df in frames.values()]
        if not indexes:
            return pd.DatetimeIndex([])
        idx = pd.DatetimeIndex(pd.to_datetime(indexes[0]))
        for other in indexes[1:]:
            idx = pd.DatetimeIndex(pd.to_datetime(idx.union(other)))
        return idx.sort_values()

    def build(
        self,
        *,
        make_features: bool = True,
        feature_names: Iterable[str] | None = None,
        feature_price_base: str = "close",
        make_features_bm_adjusted: bool = False,
        bm_df: pd.DataFrame | None = None,
        bm_path: str | Path | None = None,
        bm_field: str = "close",
        bm_symbol: str | None = None,
        **_: object,
    ) -> PriceBundle:
        price_raw = {k: self._drop_all_nan(v) for k, v in self._load_price_raw().items()}

        cols = self._common_cols(price_raw)
        if not cols:
            raise ValueError("No overlapping tickers across price files")

        self.log.info("Common tickers after drop-all-NaN: %d", len(cols))
        idx = self._full_index(price_raw)

        aligned: dict[str, pd.DataFrame] = {}
        for name, df in price_raw.items():
            use = df.loc[:, cols]
            use = use.apply(pd.to_numeric, errors="coerce")
            use = self._drop_all_nan(use)
            self.log.info("Field %s: rows=%d cols=%d", name, len(use), use.shape[1])
            aligned[name] = self.tools.align_daily(use, idx)

        price_df = pd.concat(aligned, axis=1)
        features_df = None
        features_bm_df = None

        if make_features:
            names = list(feature_names) if feature_names is not None else self.catalog.names
            feat_source = self._feature_source(price_df, price_base=feature_price_base)
            builder = FeatureBuilder(self.catalog)
            feat_df = builder.run(feat_source, names=names)
            want = set(names)
            feat_only = feat_df.loc[:, feat_df.columns.get_level_values(0).isin(want)]
            features_df = feat_only.dropna(axis=1, how="all")
            self.log.info("Features matrix shape: %s", features_df.shape)

        if make_features_bm_adjusted:
            names = list(feature_names) if feature_names is not None else self.catalog.names
            feat_source = self._feature_source(price_df, price_base=feature_price_base)
            bm_source = bm_df if bm_df is not None else self._load_bm_df(bm_path)
            bm_ret = self._bm_returns(bm_source, field=bm_field, symbol=bm_symbol)
            bm_feat = build_bm_adjusted_features(feat_source, bm_ret, names)
            features_bm_df = bm_feat.dropna(axis=1, how="all")
            self.log.info("BM-adjusted features matrix shape: %s", features_bm_df.shape)

        return PriceBundle(price=price_df, features=features_df, features_bm=features_bm_df)

    def save(
        self,
        bundle: PriceBundle,
        *,
        price_out: str | Path | None = None,
        features_out: str | Path | None = None,
        features_bm_out: str | Path | None = None,
        chunk_rows: int | None = None,
        **_: object,
    ) -> PriceBundle:
        price_path = Path(price_out) if price_out is not None else self.config.price_out
        chunk = chunk_rows if chunk_rows is not None else self.config.chunk_rows

        self.log.info("Price matrix shape after align: %s", bundle.price.shape)
        with tqdm(total=1, desc="save_price", unit="file") as bar:
            self.tools.save_parquet(bundle.price, price_path, chunk_rows=chunk)
            bar.update(1)

        if bundle.features is not None:
            feat_path = Path(features_out) if features_out is not None else self.config.features_out
            with tqdm(total=1, desc="save_features", unit="file") as bar:
                self.tools.save_parquet(bundle.features, feat_path, chunk_rows=chunk)
                bar.update(1)

        if bundle.features_bm is not None:
            feat_bm_path = (
                Path(features_bm_out) if features_bm_out is not None else self.config.features_bm_out
            )
            with tqdm(total=1, desc="save_features_bm", unit="file") as bar:
                self.tools.save_parquet(bundle.features_bm, feat_bm_path, chunk_rows=chunk)
                bar.update(1)

        return bundle

    def run(
        self,
        *,
        make_features: bool = True,
        feature_names: Iterable[str] | None = None,
        feature_price_base: str = "close",
        make_features_bm_adjusted: bool = False,
        bm_df: pd.DataFrame | None = None,
        bm_path: str | Path | None = None,
        bm_field: str = "close",
        bm_symbol: str | None = None,
        price_out: str | Path | None = None,
        features_out: str | Path | None = None,
        features_bm_out: str | Path | None = None,
        chunk_rows: int | None = None,
    ) -> PriceBundle:
        bundle = self.build(
            make_features=make_features,
            feature_names=feature_names,
            feature_price_base=feature_price_base,
            make_features_bm_adjusted=make_features_bm_adjusted,
            bm_df=bm_df,
            bm_path=bm_path,
            bm_field=bm_field,
            bm_symbol=bm_symbol,
        )
        return self.save(
            bundle,
            price_out=price_out,
            features_out=features_out,
            features_bm_out=features_bm_out,
            chunk_rows=chunk_rows,
        )

    def make(
        self,
        *,
        make_features: bool = True,
        feature_names: Iterable[str] | None = None,
        price_out: str | Path | None = None,
        features_out: str | Path | None = None,
        chunk_rows: int | None = None,
    ) -> pd.DataFrame:
        return self.run(
            make_features=make_features,
            feature_names=feature_names,
            price_out=price_out,
            features_out=features_out,
            chunk_rows=chunk_rows,
        ).price
