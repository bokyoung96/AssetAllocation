import numpy as np
import pandas as pd
import pytest

from assetallocation.model.tft_dataset import (
    TFTSequenceDataset,
    build_calendar_features,
    make_supervised_tft_sequences,
)


def _frames() -> tuple[pd.DataFrame, pd.Series]:
    idx = pd.bdate_range("2024-01-02", periods=8)
    features = pd.DataFrame(
        {
            "a": np.arange(8, dtype=float),
            "b": np.arange(10, 18, dtype=float),
        },
        index=idx,
    )
    target = pd.Series([0.1, 0.2, np.nan, 0.4, 0.5, 0.6, 0.7, np.nan], index=idx, name="target")
    return features, target


def test_calendar_features_are_deterministic_and_index_aligned() -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    out = build_calendar_features(idx)

    assert out.index.equals(idx)
    assert list(out.columns) == [
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_month_start",
        "is_month_end",
    ]
    assert out.dtypes.apply(lambda dtype: dtype.kind).eq("f").all()


def test_supervised_sequences_skip_missing_targets_and_preserve_target_dates() -> None:
    features, target = _frames()
    seq = make_supervised_tft_sequences(features, target, lookback=3, horizon=2)

    assert seq.observed.shape == (3, 3, 2)
    assert seq.known_past.shape == (3, 3, 6)
    assert seq.known_future.shape == (3, 2, 6)
    assert seq.targets.tolist() == pytest.approx([0.4, 0.5, 0.6])
    assert seq.target_index.tolist() == list(features.index[3:6])
    assert seq.feature_columns == ["a", "b"]


def test_dataset_returns_torch_ready_arrays() -> None:
    features, target = _frames()
    seq = make_supervised_tft_sequences(features, target, lookback=3, horizon=2)
    ds = TFTSequenceDataset(seq)

    sample = ds[0]

    assert set(sample) == {"observed", "known_past", "known_future", "target"}
    assert tuple(sample["observed"].shape) == (3, 2)
    assert tuple(sample["known_past"].shape) == (3, 6)
    assert tuple(sample["known_future"].shape) == (2, 6)
    assert float(sample["target"]) == pytest.approx(0.4)
