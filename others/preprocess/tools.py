from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm as _norm

from SP500.root import PRICE_PARQUET


@dataclass(frozen=True, slots=True)
class ParquetConfig:
    default_path: Path = PRICE_PARQUET
    chunk_rows: int | None = None
    env_var: str = "GRADS_PARQUET_CHUNK_ROWS"


@dataclass(slots=True)
class Tools:
    parquet: ParquetConfig = field(default_factory=ParquetConfig)

    def ensure_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            out = df.copy()
            out.index = pd.to_datetime(out.index)
            return out
        return df

    def align_daily(self, df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
        return df.reindex(idx).ffill()

    def align_merge(self, *dfs: pd.DataFrame) -> pd.DataFrame:
        if not dfs:
            return pd.DataFrame()
        out = dfs[0]
        for d in dfs[1:]:
            out = out.join(d, how="outer")
        return out.ffill()

    def rolling_zscore(
        self,
        df: pd.DataFrame,
        window: int,
        *,
        min_periods: int | None = None,
        clip: float | None = 5.0,
    ) -> pd.DataFrame:
        mp = window if min_periods is None else min_periods
        mean = df.rolling(window, min_periods=mp).mean()
        std = df.rolling(window, min_periods=mp).std()
        out = (df - mean) / std
        if clip is not None:
            out = out.clip(-clip, clip)
        return out

    def expanding_zscore(
        self,
        df: pd.DataFrame,
        *,
        min_periods: int = 20,
        clip: float | None = 5.0,
    ) -> pd.DataFrame:
        mean = df.expanding(min_periods=min_periods).mean()
        std = df.expanding(min_periods=min_periods).std()
        out = (df - mean) / std
        if clip is not None:
            out = out.clip(-clip, clip)
        return out

    def cross_sectional_zscore(self, df: pd.DataFrame, *, clip: float | None = 5.0) -> pd.DataFrame:
        mean = df.mean(axis=1)
        std = df.std(axis=1)
        out = df.sub(mean, axis=0).div(std, axis=0)
        if clip is not None:
            out = out.clip(-clip, clip)
        return out

    def cross_sectional_ranknorm(self, df: pd.DataFrame, *, gaussian: bool = True) -> pd.DataFrame:
        ranks = df.rank(axis=1, method="average", na_option="keep")
        counts = df.notna().sum(axis=1)
        u = ranks.sub(0.5).div(counts.replace(0, np.nan), axis=0)

        if gaussian:
            eps = 1e-6
            u = u.clip(eps, 1 - eps)
            return pd.DataFrame(_norm.ppf(u), index=df.index, columns=df.columns)

        return pd.DataFrame(u, index=df.index, columns=df.columns)

    def apply_scaling(self, df: pd.DataFrame, *, mode: str, **kwargs) -> pd.DataFrame:
        if mode == "ts_roll_z":
            return self.rolling_zscore(df, **kwargs)
        if mode == "ts_expand_z":
            return self.expanding_zscore(df, **kwargs)
        if mode == "cs_z":
            return self.cross_sectional_zscore(df, **kwargs)
        if mode == "cs_ranknorm":
            return self.cross_sectional_ranknorm(df, **kwargs)
        raise ValueError(f"Unsupported scaling mode: {mode}")

    def _resolve_chunk_rows(self, chunk_rows: Optional[int]) -> Optional[int]:
        if chunk_rows is not None:
            return chunk_rows if chunk_rows > 0 else None
        if self.parquet.chunk_rows is not None:
            return self.parquet.chunk_rows if self.parquet.chunk_rows > 0 else None
        env = os.getenv(self.parquet.env_var, "").strip()
        if not env:
            return None
        try:
            parsed = int(env)
        except ValueError:
            return None
        return parsed if parsed > 0 else None

    def save_parquet(
        self,
        df: Any,
        path: str | Path | None = None,
        *,
        chunk_rows: Optional[int] = None,
    ) -> None:
        dest = Path(path) if path is not None else self.parquet.default_path
        dest.parent.mkdir(parents=True, exist_ok=True)

        df = df.copy(deep=False)
        df.index = pd.to_datetime(df.index)
        idx_name = df.index.name or "date"
        df.index.name = idx_name
        if not isinstance(df.columns, pd.MultiIndex):
            if not all(isinstance(c, str) for c in df.columns):
                df.columns = [str(c) for c in df.columns]

        chunk_rows = self._resolve_chunk_rows(chunk_rows)
        if not chunk_rows or chunk_rows <= 0 or len(df) == 0:
            df.to_parquet(dest, index=True)
            return

        writer = None
        schema = None
        try:
            for start in range(0, len(df), int(chunk_rows)):
                batch = df.iloc[start : start + int(chunk_rows)]
                obj_cols = list(batch.select_dtypes(include=["object"]).columns)
                if obj_cols:
                    batch = batch.copy()
                    for col in obj_cols:
                        batch[col] = batch[col].astype("string")
                table = pa.Table.from_pandas(batch, preserve_index=True)
                if writer is None:
                    schema = pa.schema([field.with_nullable(True) for field in table.schema])
                    schema = schema.with_metadata(table.schema.metadata)
                    writer = pq.ParquetWriter(str(dest), schema=schema)
                if table.schema != schema:
                    table = table.cast(schema)
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
