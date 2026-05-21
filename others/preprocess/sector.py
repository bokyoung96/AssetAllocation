from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PREPROCESS_DIR = Path(__file__).resolve().parent
SP500_DIR = PREPROCESS_DIR.parent
REPO_ROOT = SP500_DIR.parent
for cand in (REPO_ROOT, SP500_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from SP500.root import BM_PARQUET, DATA_DIR, PRICE_PARQUET, SECTOR_PARQUET
from SP500.preprocess.pipeline import BasePipeline
from SP500.preprocess.tools import Tools


@dataclass(slots=True)
class SectorPipeline(BasePipeline[pd.DataFrame]):
    data_dir: Path = DATA_DIR
    out_path: Path = SECTOR_PARQUET
    tools: Tools = field(default_factory=Tools)

    LEVEL_PREFIX: dict[str, str] = field(
        default_factory=lambda: {
            "sector": "gics_sector_",
            "industry_group": "gics_industry_group_",
            "industry": "gics_industry_",
            "sub_industry": "gics_sub_industry_",
        }
    )

    @staticmethod
    def _ensure_dt_index(index: pd.Index | pd.DatetimeIndex) -> pd.DatetimeIndex:
        idx = pd.DatetimeIndex(pd.to_datetime(index)).sort_values()
        return idx

    @staticmethod
    def _clean_values(df: pd.DataFrame) -> pd.DataFrame:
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
        out = out.dropna(axis=1, how="all")
        return out

    @staticmethod
    def _parse_dates(values: pd.Series) -> pd.Series:
        txt = values.astype(str).str.strip()
        dt = pd.to_datetime(txt, format="%m/%d/%Y", errors="coerce")
        num = pd.to_numeric(txt, errors="coerce")
        dt_num = pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
        return dt.fillna(dt_num)

    def _resolve_latest(self, prefix: str) -> Path:
        cands = sorted(
            p
            for p in Path(self.data_dir).glob(f"{prefix}*")
            if p.suffix.lower() in {".csv", ".xls", ".xlsx"}
        )
        if not cands:
            raise FileNotFoundError(f"No file found for prefix '{prefix}' under {self.data_dir}")
        return cands[-1]

    def _load_gics(self, path: Path) -> pd.DataFrame:
        if path.suffix.lower() in {".xls", ".xlsx"}:
            raw = pd.read_excel(path, header=None)
        else:
            raw = pd.read_csv(path, header=None, low_memory=False)

        ticker_row_idx = raw.index[raw[0] == "FSYM_TICKER_REGION_LOCAL"]
        if len(ticker_row_idx) == 0:
            raise ValueError(f"FSYM_TICKER_REGION_LOCAL row not found in {path}")
        tick_idx = int(ticker_row_idx[0])

        raw_tickers = raw.loc[tick_idx].tolist()[1:]
        valid_cols: list[tuple[int, str]] = []
        for idx, t in enumerate(raw_tickers, start=1):
            if pd.isna(t):
                continue
            s = str(t).strip()
            if not s or s == "#VALUE!":
                continue
            valid_cols.append((idx, s))

        data = raw.iloc[tick_idx + 1 :].copy()
        dt = self._parse_dates(data.iloc[:, 0])
        mask = dt.notna()
        data = data.loc[mask].copy()
        if data.empty:
            raise ValueError(f"No dated rows parsed from {path}")
        data.iloc[:, 0] = dt.loc[mask].values

        ncols = data.shape[1]
        keep_idx = [0] + [i for i, _ in valid_cols if i < ncols]
        cols = ["date"] + [t for i, t in valid_cols if i < ncols]
        data = data.iloc[:, keep_idx]
        data.columns = pd.Index(cols, dtype="object")
        data = data.set_index("date").sort_index()
        data = data.loc[:, ~data.columns.duplicated()]
        data = self._clean_values(data)
        return self.tools.ensure_datetime_index(data)

    @staticmethod
    def _expand_daily(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        full_index = pd.date_range(df.index.min(), df.index.max(), freq="D")
        out = df.reindex(full_index).ffill()
        out.index.name = "date"
        return out

    def _reference_index(self, align_path: Path | None = None) -> pd.DatetimeIndex | None:
        cand = Path(align_path) if align_path is not None else None
        if cand is None:
            if Path(PRICE_PARQUET).exists():
                cand = Path(PRICE_PARQUET)
            elif Path(BM_PARQUET).exists():
                cand = Path(BM_PARQUET)
        if cand is None or not cand.exists():
            return None
        ref = pd.read_parquet(cand)
        return self._ensure_dt_index(ref.index)

    @staticmethod
    def _align_to_index(df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
        if df.empty:
            out = df.copy()
            out.index = idx
            out.index.name = "date"
            return out
        out = df.reindex(idx).ffill()
        out.index.name = "date"
        return out

    def build(
        self,
        *,
        expand_daily: bool = True,
        trading_index: pd.DatetimeIndex | pd.Index | None = None,
        align_path: Path | None = None,
        **_: object,
    ) -> pd.DataFrame:
        ref_idx: pd.DatetimeIndex | None = None
        if trading_index is not None:
            ref_idx = self._ensure_dt_index(trading_index)
        elif expand_daily:
            ref_idx = self._reference_index(align_path=align_path)

        level_frames: dict[str, pd.DataFrame] = {}
        for level, prefix in self.LEVEL_PREFIX.items():
            path = self._resolve_latest(prefix)
            df = self._load_gics(path)
            if expand_daily:
                df = self._align_to_index(df, ref_idx) if ref_idx is not None else self._expand_daily(df)
            level_frames[level] = df

        if not level_frames:
            empty_cols = pd.MultiIndex.from_arrays([[], []], names=["level", "ticker"])
            return pd.DataFrame(index=pd.DatetimeIndex([], name="date"), columns=empty_cols)

        merged = pd.concat(level_frames, axis=1)
        merged.columns = merged.columns.set_names(["level", "ticker"])
        merged = merged.sort_index()
        merged = merged.sort_index(axis=1, level=[0, 1])
        merged.index.name = "date"
        return merged

    def save(
        self,
        data: pd.DataFrame,
        *,
        out_path: Path | None = None,
        chunk_rows: int | None = None,
        **_: object,
    ) -> Path:
        dest = Path(out_path) if out_path is not None else Path(self.out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.tools.save_parquet(data, dest, chunk_rows=chunk_rows)
        return dest
