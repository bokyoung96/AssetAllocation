from pathlib import Path

import pandas as pd
import pytest

from assetallocation.data.loader import OhlcConverter


def test_ohlc_converter_reads_bloomberg_style_headers(tmp_path: Path) -> None:
    source = tmp_path / "bb.xlsx"
    raw = pd.DataFrame(index=range(9), columns=range(9), dtype=object)
    raw.iloc[5, 0] = "Dates"
    raw.iloc[3, 1] = "SPY US Equity"
    raw.iloc[3, 5] = "IEF US Equity"
    fields = ["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST"]
    for offset, field in enumerate(fields):
        raw.iloc[5, 1 + offset] = field
        raw.iloc[5, 5 + offset] = field
    for row, date in enumerate(pd.date_range("2024-01-02", periods=3), start=6):
        raw.iloc[row, 0] = date
        raw.iloc[row, 1:5] = [100 + row, 101 + row, 99 + row, 100.5 + row]
        raw.iloc[row, 5:9] = [90 + row, 91 + row, 89 + row, 90.5 + row]
    raw.to_excel(source, index=False, header=False)

    frames = OhlcConverter(source, tmp_path).read()

    assert set(frames) == {"open", "high", "low", "close"}
    assert list(frames["close"].columns) == ["SPY US Equity", "IEF US Equity"]
    assert frames["close"].index.name == "date"
    assert frames["close"].iloc[0].to_dict() == {"SPY US Equity": 106.5, "IEF US Equity": 96.5}


def test_ohlc_converter_rejects_duplicate_symbols(tmp_path: Path) -> None:
    source = tmp_path / "bb.xlsx"
    raw = pd.DataFrame(index=range(7), columns=range(9), dtype=object)
    raw.iloc[5, 0] = "Dates"
    raw.iloc[3, 1] = "SPY US Equity"
    raw.iloc[3, 5] = "SPY US Equity"
    for offset, field in enumerate(["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST"]):
        raw.iloc[5, 1 + offset] = field
        raw.iloc[5, 5 + offset] = field
    raw.iloc[6, 0] = pd.Timestamp("2024-01-02")
    raw.to_excel(source, index=False, header=False)

    with pytest.raises(ValueError, match="duplicate symbol"):
        OhlcConverter(source, tmp_path).read()
