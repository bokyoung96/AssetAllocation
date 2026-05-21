from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import ast

import pandas as pd

PREPROCESS_DIR = Path(__file__).resolve().parent
SP500_DIR = PREPROCESS_DIR.parent
REPO_ROOT = SP500_DIR.parent
for cand in (REPO_ROOT, SP500_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from SP500.root import (
    BM_PARQUET,
    DATA_DIR,
    FEATURES_PRICE_BM_PARQUET,
    FEATURES_PRICE_PARQUET,
    PRICE_PARQUET,
    SECTOR_PARQUET,
)


@dataclass(slots=True)
class Load:
    price_path: Path = PRICE_PARQUET
    features_path: Path = FEATURES_PRICE_PARQUET
    features_bm_path: Path = FEATURES_PRICE_BM_PARQUET
    bm_path: Path = BM_PARQUET
    univ_path: Path = DATA_DIR / "processed" / "univ" / "sedol_daily.parquet"
    sector_path: Path = SECTOR_PARQUET

    def _read(self, path: Path) -> pd.DataFrame:
        df = pd.read_parquet(path)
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

    @property
    def price(self) -> pd.DataFrame:
        return self._read(self.price_path)

    @property
    def features(self) -> pd.DataFrame:
        return self._read(self.features_path)

    @property
    def features_bm_adjusted(self) -> pd.DataFrame:
        return self._read(self.features_bm_path)

    @property
    def bm(self) -> pd.DataFrame:
        return self._read(self.bm_path)

    @property
    def univ(self) -> pd.DataFrame:
        return self._read(self.univ_path)

    @property
    def sector(self) -> pd.DataFrame:
        return self._read(self.sector_path)


if __name__ == "__main__":
    loader = Load()
    price = loader.price
    features = loader.features
    features_bm_adjusted = loader.features_bm_adjusted
    bm = loader.bm
    univ = loader.univ
    sector = loader.sector
