import numpy as np
import pandas as pd

from assetallocation.feature.builder import ASSETALLOCATION_TICKERS, FeatureBuilder


def _frames() -> dict[str, pd.DataFrame]:
    idx = pd.bdate_range("2024-01-02", periods=80)
    columns = list(ASSETALLOCATION_TICKERS)
    base = pd.DataFrame(index=idx, columns=columns, dtype=float)
    for i, ticker in enumerate(columns, start=1):
        base[ticker] = 100.0 + i + np.arange(len(idx), dtype=float) * (0.1 + i / 1000.0)
    base["USYC2Y10 Index"] = np.linspace(0.5, -0.5, len(idx))
    base["USYC3M2Y Index"] = np.linspace(0.2, -0.2, len(idx))
    base["USGG10YR Index"] = np.linspace(4.0, 4.5, len(idx))
    return {
        "open": base - 0.2,
        "high": base + 0.5,
        "low": base - 0.5,
        "close": base,
    }


def test_feature_builder_keeps_spy_ief_target_alignment(tmp_path) -> None:
    builder = FeatureBuilder(
        data_dir=tmp_path,
        output_dir=tmp_path,
        horizons=(5, 20),
        volatility_windows=(5,),
        zscore_window=10,
    )
    frames = _frames()

    features = builder.build_features(frames)
    targets = builder.build_targets(frames)

    assert features.index.equals(targets.index)
    assert "spy_ret_1d" in features
    assert "ief_ret_1d" in features
    assert "target_spy_excess_ief_fwd_20d" in targets
    assert "spy_vs_ief_mom_20d" in features
    assert features.loc[features.index[-1], "curve_2y10_inverted"] == 1.0

    t = targets.index[10]
    spy = frames["close"]["SPY US Equity"]
    ief = frames["close"]["IEF US Equity"]
    expected = spy.shift(-21).loc[t] / spy.shift(-1).loc[t] - 1.0
    expected -= ief.shift(-21).loc[t] / ief.shift(-1).loc[t] - 1.0
    assert targets.loc[t, "target_spy_excess_ief_fwd_20d"] == expected
