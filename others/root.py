from __future__ import annotations

from pathlib import Path
from typing import Final


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "DATA"
PROCESSED_DIR = DATA_DIR / "processed"
TFT_DIR = ROOT / "tft"
TRANSFORMER_DIR = ROOT / "transformer"

TFT_ARTIFACTS_DIR = TFT_DIR / "artifacts"
TRANSFORMER_ARTIFACTS_DIR = TRANSFORMER_DIR / "artifacts"

TFT_REPORTS_DIR = TFT_ARTIFACTS_DIR / "report"
TRANSFORMER_REPORTS_DIR = TRANSFORMER_ARTIFACTS_DIR / "report"

PRICE_PARQUET = PROCESSED_DIR / "price.parquet"
FEATURES_DIR = PROCESSED_DIR / "features"
FEATURES_PRICE_PARQUET = FEATURES_DIR / "features_price.parquet"
FEATURES_PRICE_BM_PARQUET = FEATURES_DIR / "features_price_bm_adjusted.parquet"
BM_PARQUET = PROCESSED_DIR / "bm" / "bm_ohlct.parquet"
UNIVERSE_PARQUET = PROCESSED_DIR / "univ" / "sedol_daily.parquet"
SECTOR_PARQUET = PROCESSED_DIR / "sector" / "gics.parquet"

DEFAULT_WEIGHT_SCHEME: Final[str] = "equal"
VALID_WEIGHT_SCHEMES: Final[tuple[str, ...]] = ("equal", "cap")
BM_SYMBOL_BY_WEIGHT: Final[dict[str, str]] = {
    "equal": "SPXEKW",
    "cap": "SP50",
}


def resolve_weight_scheme(weight_scheme: str | None = None) -> str:
    scheme = (weight_scheme or DEFAULT_WEIGHT_SCHEME).strip().lower()
    if scheme not in BM_SYMBOL_BY_WEIGHT:
        raise ValueError(f"Unsupported weight_scheme: {weight_scheme!r}. Use one of {VALID_WEIGHT_SCHEMES}.")
    return scheme


def resolve_bm_symbol(weight_scheme: str | None = None, *, bm_symbol: str | None = None) -> str:
    if bm_symbol is not None and str(bm_symbol).strip():
        return str(bm_symbol).strip()
    scheme = resolve_weight_scheme(weight_scheme)
    return BM_SYMBOL_BY_WEIGHT[scheme]
