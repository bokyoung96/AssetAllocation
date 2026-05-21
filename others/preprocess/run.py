from __future__ import annotations

import logging
import sys
from pathlib import Path

PREPROCESS_DIR = Path(__file__).resolve().parent
SP500_DIR = PREPROCESS_DIR.parent
REPO_ROOT = SP500_DIR.parent

for cand in (REPO_ROOT, SP500_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from SP500.preprocess.bm import BenchmarkPipeline
from SP500.preprocess.price import PricePipeline
from SP500.preprocess.sector import SectorPipeline
from SP500.preprocess.tools import Tools
from SP500.preprocess.univ import UniversePipeline


PARQUET_CHUNK_ROWS = 200_000
MAKE_BM_ADJ_FEATURES = True
FEATURE_PRICE_BASE = "close"  # "close" or "tr"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tools = Tools()

    bm = BenchmarkPipeline(tools=tools)
    bm_df = bm.run(chunk_rows=PARQUET_CHUNK_ROWS)
    logging.info("bm saved: %s", bm_df.shape)

    sector = SectorPipeline(tools=tools)
    sector_df = sector.run(chunk_rows=PARQUET_CHUNK_ROWS, trading_index=bm_df.index)
    logging.info("sector saved: %s", sector_df.shape)

    price = PricePipeline(tools=tools)
    bundle = price.run(
        make_features=True,
        feature_price_base=FEATURE_PRICE_BASE,
        make_features_bm_adjusted=MAKE_BM_ADJ_FEATURES,
        bm_df=bm_df if MAKE_BM_ADJ_FEATURES else None,
        bm_field="tr",
        bm_symbol="SP50",  # explicit benchmark symbol for BM-adjusted features
        chunk_rows=PARQUET_CHUNK_ROWS,
    )
    logging.info("price saved: %s", bundle.price.shape)
    if bundle.features is not None:
        logging.info("features saved: %s", bundle.features.shape)
    if bundle.features_bm is not None:
        logging.info("features_bm_adjusted saved: %s", bundle.features_bm.shape)

    univ = UniversePipeline(tools=tools)
    univ_df = univ.run(chunk_rows=PARQUET_CHUNK_ROWS)
    logging.info("univ saved: %s", univ_df.shape)


if __name__ == "__main__":
    main()
