from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True, slots=True)
class TFTSequenceArrays:
    observed: np.ndarray
    known_past: np.ndarray
    known_future: np.ndarray
    targets: np.ndarray
    target_index: pd.DatetimeIndex
    feature_columns: list[str]
    known_columns: list[str]


def build_calendar_features(index: pd.Index) -> pd.DataFrame:
    dates = pd.DatetimeIndex(pd.to_datetime(index))
    dow = dates.dayofweek.to_numpy(dtype=np.float32)
    month = dates.month.to_numpy(dtype=np.float32)
    data = {
        "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        "month_sin": np.sin(2.0 * np.pi * month / 12.0),
        "month_cos": np.cos(2.0 * np.pi * month / 12.0),
        "is_month_start": np.asarray(dates.is_month_start, dtype=np.float32),
        "is_month_end": np.asarray(dates.is_month_end, dtype=np.float32),
    }
    out = pd.DataFrame(data, index=dates, dtype=np.float32)
    out.index.name = getattr(index, "name", None)
    return out


def make_supervised_tft_sequences(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    lookback: int,
    horizon: int,
) -> TFTSequenceArrays:
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if not features.index.equals(target.index):
        raise ValueError("features and target must share the same index")

    x = features.sort_index().astype(float)
    y = target.reindex(x.index).astype(float)
    calendar = build_calendar_features(x.index)

    observed_rows: list[np.ndarray] = []
    known_past_rows: list[np.ndarray] = []
    known_future_rows: list[np.ndarray] = []
    targets: list[float] = []
    target_dates: list[pd.Timestamp] = []

    max_end = len(x) - horizon
    for end in range(lookback - 1, max_end):
        target_value = y.iloc[end]
        if not np.isfinite(target_value):
            continue
        start = end - lookback + 1
        future_start = end + 1
        future_end = end + horizon + 1
        observed = x.iloc[start : end + 1].to_numpy(dtype=np.float32)
        if not np.isfinite(observed).any():
            continue
        observed_rows.append(observed)
        known_past_rows.append(calendar.iloc[start : end + 1].to_numpy(dtype=np.float32))
        known_future_rows.append(calendar.iloc[future_start:future_end].to_numpy(dtype=np.float32))
        targets.append(float(target_value))
        target_dates.append(pd.Timestamp(x.index[end]))

    return TFTSequenceArrays(
        observed=np.asarray(observed_rows, dtype=np.float32),
        known_past=np.asarray(known_past_rows, dtype=np.float32),
        known_future=np.asarray(known_future_rows, dtype=np.float32),
        targets=np.asarray(targets, dtype=np.float32),
        target_index=pd.DatetimeIndex(target_dates, name=x.index.name),
        feature_columns=list(x.columns),
        known_columns=list(calendar.columns),
    )


class TFTSequenceDataset(Dataset):
    def __init__(self, arrays: TFTSequenceArrays):
        self.arrays = arrays

    def __len__(self) -> int:
        return int(self.arrays.targets.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "observed": torch.from_numpy(np.ascontiguousarray(self.arrays.observed[index])),
            "known_past": torch.from_numpy(np.ascontiguousarray(self.arrays.known_past[index])),
            "known_future": torch.from_numpy(np.ascontiguousarray(self.arrays.known_future[index])),
            "target": torch.tensor(float(self.arrays.targets[index]), dtype=torch.float32),
        }
