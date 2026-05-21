from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

PREPROCESS_DIR = Path(__file__).resolve().parent
SP500_DIR = PREPROCESS_DIR.parent
REPO_ROOT = SP500_DIR.parent
for cand in (REPO_ROOT, SP500_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from SP500.root import DATA_DIR
from SP500.preprocess.pipeline import BasePipeline
from SP500.preprocess.tools import Tools


@dataclass(slots=True)
class UniversePipeline(BasePipeline[pd.DataFrame]):
    monthly_path: Path | None = None
    whole_path: Path | None = None
    out_path: Path | None = None
    tools: Tools = field(default_factory=Tools)

    @staticmethod
    def resolve_latest(pattern: str, base: Path = DATA_DIR) -> Path:
        files = sorted(base.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No files match pattern {pattern} under {base}")
        return files[-1]

    @staticmethod
    def read_mapping(path: Path) -> dict[str, str]:
        df = pd.read_csv(
            path,
            skiprows=4,
            names=["item", "sedol", "fsym_ticker", "fg_company_name"],
        )
        df = df.dropna(subset=["sedol", "fsym_ticker"])
        df["sedol"] = df["sedol"].astype(str).str.strip()
        df["fsym_ticker"] = df["fsym_ticker"].astype(str).str.strip()
        mapping = dict(zip(df["sedol"], df["fsym_ticker"]))
        if not mapping:
            raise ValueError("Empty sedol->ticker mapping from whole file")
        return mapping

    @staticmethod
    def read_monthly_rows(path: Path) -> list[tuple[pd.Timestamp, list[str]]]:
        df = pd.read_csv(path, skiprows=5, header=None)
        df = df.dropna(axis=1, how="all")
        df = df[df[0].ne("SEDOL")].copy()
        df.rename(columns={0: "date"}, inplace=True)  # type: ignore[arg-type]
        df["date"] = pd.to_numeric(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])  # type: ignore[call-overload]
        df["date"] = pd.to_datetime(df["date"], unit="D", origin="1899-12-30")

        rows: list[tuple[pd.Timestamp, list[str]]] = []
        for _, row in df.iterrows():
            date_val = row["date"]
            date_ts = date_val if isinstance(date_val, pd.Timestamp) else pd.Timestamp(date_val)  # type: ignore[arg-type]
            if pd.isna(date_ts):
                continue
            sedols = [
                str(x).strip()
                for x in row.iloc[1:]
                if pd.notna(x) and str(x).strip() != ""
            ]
            rows.append((date_ts, sedols))
        if not rows:
            raise ValueError("No monthly rows parsed from sedol monthly file")
        return rows

    def _build_matrix(self, rows: Iterable[tuple[pd.Timestamp, list[str]]], mapping: dict[str, str]) -> pd.DataFrame:
        monthly = list(rows)
        tickers: set[str] = set()
        for _, sedols in monthly:
            tickers.update(mapping[s] for s in sedols if s in mapping)
        if not tickers:
            raise ValueError("No mapped tickers found in monthly data")

        dates = [d for d, _ in monthly]
        idx = pd.DatetimeIndex(dates).sort_values()
        cols = sorted(tickers)

        base = pd.DataFrame(0, index=pd.Index(idx.unique()), columns=pd.Index(cols), dtype="int8")
        for date, sedols in monthly:
            tickers_here = [mapping[s] for s in sedols if s in mapping]
            if tickers_here:
                base.loc[date, tickers_here] = 1

        full_index = pd.date_range(start=idx.min(), end=idx.max(), freq="D")
        daily = base.reindex(full_index).ffill().fillna(0).astype("int8")
        daily.index.name = "date"
        return daily

    def build(self, **_: object) -> pd.DataFrame:
        monthly_path = self.monthly_path or self.resolve_latest("SPY_sedol_monthly_*.csv")
        whole_path = self.whole_path or self.resolve_latest("SPY_sedol_whole_*.csv")

        mapping = self.read_mapping(whole_path)
        monthly_rows = self.read_monthly_rows(monthly_path)
        daily = self._build_matrix(monthly_rows, mapping)
        return daily

    def save(
        self,
        data: pd.DataFrame,
        *,
        out_path: Path | None = None,
        chunk_rows: int | None = None,
        **_: object,
    ) -> Path:
        dest = out_path or self.out_path or (DATA_DIR / "processed" / "univ" / "sedol_daily.parquet")
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.tools.save_parquet(data, dest, chunk_rows=chunk_rows)
        return dest
