# TFT Regression Asset Allocation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the baseline model stack with one compact TFT regression workflow that predicts 20-trading-day SPY excess return over IEF and backtests SPY/IEF allocation with a default 20-business-day rebalance policy.

**Architecture:** Keep `others/` as imported reference code only. Production code lives under `model/`, with a project-level `pyproject.toml`, tested rebalance policies in `model/allocation.py`, a supervised sequence dataset in `model/tft_dataset.py`, a compact TFT regressor in `model/tft_model.py`, and a single orchestration runner in `model/tft_runner.py`.

**Tech Stack:** Python 3.11+, uv, pandas, pyarrow, numpy, PyTorch with MacBook `mps` support, matplotlib, pytest.

---

## File Structure

- Create: `pyproject.toml`
  - Declares package metadata, runtime dependencies, and pytest dependency.
  - Maps the repository root package to import name `assetallocation`.

- Create: `tests/test_allocation.py`
  - Verifies 20-business-day, calendar-monthly, weekly, and threshold rebalance behavior.

- Create: `tests/test_tft_dataset.py`
  - Verifies sequence construction, calendar known features, missing target handling, and date alignment.

- Create: `tests/test_tft_model.py`
  - Verifies device resolution, forward shape, and one small optimization step.

- Create: `tests/test_tft_runner.py`
  - Verifies a tiny in-memory walk-forward run writes expected artifacts without full production training.

- Modify: `model/allocation.py`
  - Keep `score_to_two_asset_weights`.
  - Replace single-purpose weekly helper with policy-based rebalance helpers.

- Replace: `model/tft_dataset.py`
  - Build daily market-state TFT samples from `features.parquet` and `targets.parquet`.

- Replace: `model/tft_model.py`
  - Use compact TFT regression components adapted from `others/tft`, without stock-picking assumptions.

- Replace: `model/tft_runner.py`
  - Load features/targets, run purged walk-forward TFT training, write predictions/weights/folds/diagnostics/backtests.

- Modify: `model/MODEL_MAP.md`
  - Describe the TFT-only model stack and remove baseline wording.

- Delete: `model/ridge.py`
- Delete: `model/lightgbm_model.py`
- Delete: `model/lightgbm_runner.py`
- Delete: `model/runner.py`
  - The user explicitly wants no baseline model stack.

---

## Task 1: Add Packaging And Dependencies

**Files:**
- Create: `pyproject.toml`

- [ ] **Step 1: Create project metadata**

Create `pyproject.toml` with this content:

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "assetallocation"
version = "0.1.0"
description = "Two-asset SPY/IEF allocation research with TFT regression"
requires-python = ">=3.11,<3.14"
dependencies = [
  "matplotlib>=3.8,<4",
  "numpy>=1.26,<3",
  "pandas>=2.2,<3",
  "pyarrow>=15,<23",
  "torch>=2.3,<3",
]

[project.optional-dependencies]
dev = [
  "pytest>=8,<9",
]

[tool.setuptools]
packages = [
  "assetallocation",
  "assetallocation.backtesting",
  "assetallocation.data",
  "assetallocation.feature",
  "assetallocation.model",
]

[tool.setuptools.package-dir]
assetallocation = "."

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

- [ ] **Step 2: Verify package imports**

Run:

```powershell
uv run --extra dev python -c "import assetallocation; import assetallocation.model.allocation; print(assetallocation.__doc__)"
```

Expected: command exits 0 and prints:

```text
assetallocation allocation research package.
```

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "Prepare package metadata for TFT allocation workflow" -m "The model runner uses assetallocation.* imports, so the repository needs explicit packaging before replacing the model stack. This also defines the Mac-compatible PyTorch dependency used by the later TFT runner.

Constraint: Primary training target is MacBook with PyTorch MPS
Confidence: high
Scope-risk: narrow
Tested: uv run --extra dev python -c import smoke
Not-tested: Full TFT training"
```

---

## Task 2: Add Rebalance Policies

**Files:**
- Modify: `model/allocation.py`
- Create: `tests/test_allocation.py`

- [ ] **Step 1: Write failing rebalance tests**

Create `tests/test_allocation.py`:

```python
import pandas as pd

from assetallocation.model.allocation import (
    rebalance_calendar_monthly,
    rebalance_fixed_interval,
    rebalance_signal_threshold,
    rebalance_weekly,
    score_to_two_asset_weights,
)


def _daily_weights() -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=45)
    score = pd.Series([i / 1000.0 for i in range(len(idx))], index=idx)
    return score_to_two_asset_weights(score, scale=10.0)


def test_fixed_interval_rebalance_holds_between_20_business_day_updates() -> None:
    weights = _daily_weights()
    out = rebalance_fixed_interval(weights, interval=20)

    assert out.index.equals(weights.index)
    assert out.iloc[0].equals(weights.iloc[0])
    assert out.iloc[1].equals(weights.iloc[0])
    assert out.iloc[19].equals(weights.iloc[0])
    assert out.iloc[20].equals(weights.iloc[20])
    assert out.iloc[21].equals(weights.iloc[20])
    assert out.iloc[40].equals(weights.iloc[40])


def test_calendar_monthly_rebalance_uses_month_end_targets() -> None:
    weights = _daily_weights()
    out = rebalance_calendar_monthly(weights)

    jan_last = weights.loc["2024-01"].index[-1]
    feb_first = weights.loc["2024-02"].index[0]
    feb_last = weights.loc["2024-02"].index[-1]

    assert out.loc[jan_last].equals(weights.loc[jan_last])
    assert out.loc[feb_first].equals(weights.loc[jan_last])
    assert out.loc[feb_last].equals(weights.loc[feb_last])


def test_weekly_rebalance_remains_available_as_sensitivity_policy() -> None:
    weights = _daily_weights()
    out = rebalance_weekly(weights)

    first_friday = pd.Timestamp("2024-01-05")
    next_monday = pd.Timestamp("2024-01-08")

    assert out.index.equals(weights.index)
    assert out.loc[first_friday].equals(weights.loc[first_friday])
    assert out.loc[next_monday].equals(weights.loc[first_friday])


def test_signal_threshold_rebalance_updates_only_on_large_weight_change() -> None:
    idx = pd.bdate_range("2024-01-02", periods=5)
    target = pd.DataFrame(
        {
            "SPY US Equity": [0.50, 0.54, 0.56, 0.70, 0.71],
            "IEF US Equity": [0.50, 0.46, 0.44, 0.30, 0.29],
        },
        index=idx,
    )

    out = rebalance_signal_threshold(target, threshold=0.10)

    assert out.iloc[0].equals(target.iloc[0])
    assert out.iloc[1].equals(target.iloc[0])
    assert out.iloc[2].equals(target.iloc[0])
    assert out.iloc[3].equals(target.iloc[3])
    assert out.iloc[4].equals(target.iloc[3])
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
uv run --extra dev pytest tests/test_allocation.py -q
```

Expected: FAIL because `rebalance_fixed_interval`, `rebalance_calendar_monthly`, and `rebalance_signal_threshold` are not defined.

- [ ] **Step 3: Implement rebalance policies**

Replace `model/allocation.py` with:

```python
import numpy as np
import pandas as pd


def score_to_two_asset_weights(
    score: pd.Series,
    *,
    scale: float = 10.0,
    min_spy_weight: float = 0.0,
    max_spy_weight: float = 1.0,
    neutral_spy_weight: float = 0.5,
) -> pd.DataFrame:
    if min_spy_weight > max_spy_weight:
        raise ValueError("min_spy_weight must be less than or equal to max_spy_weight")

    spy_weight = neutral_spy_weight + score.fillna(0.0).astype(float) * float(scale)
    spy_weight = spy_weight.clip(lower=min_spy_weight, upper=max_spy_weight)
    spy_weight = spy_weight.where(score.notna(), neutral_spy_weight)
    weights = pd.DataFrame(
        {
            "SPY US Equity": spy_weight,
            "IEF US Equity": 1.0 - spy_weight,
        },
        index=score.index,
        dtype=float,
    )
    weights = weights.replace([np.inf, -np.inf], np.nan).fillna(
        {"SPY US Equity": neutral_spy_weight, "IEF US Equity": 1.0 - neutral_spy_weight}
    )
    return weights.round(12)


def rebalance_fixed_interval(weights: pd.DataFrame, *, interval: int = 20) -> pd.DataFrame:
    if interval <= 0:
        raise ValueError("interval must be positive")
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    update_positions = list(range(0, len(target), int(interval)))
    updates = target.iloc[update_positions]
    return _forward_fill_updates(target, updates)


def rebalance_calendar_monthly(weights: pd.DataFrame) -> pd.DataFrame:
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    updates = target.groupby(pd.Grouper(freq="ME")).tail(1)
    if len(updates) == 0 or updates.index[0] != target.index[0]:
        updates = pd.concat([target.iloc[[0]], updates]).sort_index()
        updates = updates[~updates.index.duplicated(keep="last")]
    return _forward_fill_updates(target, updates)


def rebalance_weekly(weights: pd.DataFrame, rule: str = "W-FRI") -> pd.DataFrame:
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    weekly_updates = target.resample(rule).last().dropna(how="all")
    updates = pd.concat([target.iloc[[0]], weekly_updates]).sort_index()
    updates = updates[~updates.index.duplicated(keep="last")]
    return _forward_fill_updates(target, updates)


def rebalance_signal_threshold(weights: pd.DataFrame, *, threshold: float = 0.10) -> pd.DataFrame:
    if threshold < 0:
        raise ValueError("threshold must not be negative")
    if weights.empty:
        return weights.copy()

    target = weights.sort_index().astype(float)
    held_rows = []
    held = target.iloc[0]
    for _, row in target.iterrows():
        if row.sub(held).abs().max() >= float(threshold):
            held = row
        held_rows.append(held)
    return pd.DataFrame(held_rows, index=target.index, columns=target.columns).round(12)


def apply_rebalance_policy(
    weights: pd.DataFrame,
    *,
    policy: str,
    interval: int = 20,
    threshold: float = 0.10,
) -> pd.DataFrame:
    key = str(policy).strip().lower()
    if key in {"20b", "fixed_20b", "fixed_interval"}:
        return rebalance_fixed_interval(weights, interval=interval)
    if key in {"calendar_monthly", "monthly"}:
        return rebalance_calendar_monthly(weights)
    if key in {"weekly", "w-fri"}:
        return rebalance_weekly(weights)
    if key in {"signal_threshold", "threshold"}:
        return rebalance_signal_threshold(weights, threshold=threshold)
    raise ValueError(f"unknown rebalance policy: {policy}")


def _forward_fill_updates(target: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    updates = updates.reindex(columns=target.columns)
    combined = updates.reindex(target.index.union(updates.index)).sort_index().ffill()
    return combined.reindex(target.index).loc[:, target.columns].round(12)
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```powershell
uv run --extra dev pytest tests/test_allocation.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add model/allocation.py tests/test_allocation.py
git commit -m "Add allocation rebalance policies for TFT horizons" -m "The TFT target predicts a 20-trading-day forward spread, so allocation needs policy-level rebalancing instead of a hard-coded weekly helper. This adds 20B, monthly, weekly, and threshold policies behind one explicit interface.

Constraint: Default policy must align with target_spy_excess_ief_fwd_20d
Rejected: Keep weekly as the only rebalance path | target horizon and user intent favor 20B as default
Confidence: high
Scope-risk: narrow
Tested: uv run --extra dev pytest tests/test_allocation.py -q"
```

---

## Task 3: Replace TFT Dataset With Daily Market-State Sequences

**Files:**
- Replace: `model/tft_dataset.py`
- Create: `tests/test_tft_dataset.py`

- [ ] **Step 1: Write failing dataset tests**

Create `tests/test_tft_dataset.py`:

```python
import numpy as np
import pandas as pd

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
    assert seq.targets.tolist() == [0.4, 0.5, 0.6]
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
    assert float(sample["target"]) == 0.4
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_dataset.py -q
```

Expected: FAIL because the current dataset module exposes the old compact-transformer helpers, not the new TFT sequence contract.

- [ ] **Step 3: Replace dataset implementation**

Replace `model/tft_dataset.py` with:

```python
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
```

- [ ] **Step 4: Run dataset tests**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_dataset.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add model/tft_dataset.py tests/test_tft_dataset.py
git commit -m "Build TFT market-state sequence dataset" -m "The new TFT model consumes one market-state sequence per decision date instead of cross-sectional stock panels. The dataset keeps observed historical features separate from deterministic known calendar features for the decoder horizon.

Constraint: Known future inputs must not contain future market data
Rejected: Reuse others/tft panel dataset | it requires asset universe and stock-selection targets
Confidence: high
Scope-risk: moderate
Tested: uv run --extra dev pytest tests/test_tft_dataset.py -q"
```

---

## Task 4: Replace TFT Model With Compact Regression Architecture

**Files:**
- Replace: `model/tft_model.py`
- Create: `tests/test_tft_model.py`

- [ ] **Step 1: Write failing model tests**

Create `tests/test_tft_model.py`:

```python
import torch

from assetallocation.model.tft_model import TFTRegressionConfig, TFTRegressor, resolve_torch_device


def test_resolve_torch_device_auto_returns_mps_or_cpu() -> None:
    device = resolve_torch_device("auto")

    assert device.type in {"mps", "cpu"}


def test_tft_regressor_forward_shape() -> None:
    cfg = TFTRegressionConfig(
        observed_size=4,
        known_size=3,
        horizon=2,
        d_model=16,
        nhead=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
    )
    model = TFTRegressor(cfg)
    out = model(
        observed=torch.randn(5, 6, 4),
        known_past=torch.randn(5, 6, 3),
        known_future=torch.randn(5, 2, 3),
    )

    assert tuple(out.prediction.shape) == (5,)
    assert tuple(out.past_weights.shape) == (5, 6, 7)
    assert tuple(out.future_weights.shape) == (5, 2, 3)
    assert tuple(out.attention.shape) == (5, 2, 6)


def test_tft_regressor_can_optimize_one_step() -> None:
    cfg = TFTRegressionConfig(
        observed_size=4,
        known_size=3,
        horizon=2,
        d_model=16,
        nhead=2,
        n_layers=1,
        d_ff=32,
        dropout=0.1,
    )
    model = TFTRegressor(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    target = torch.randn(5)

    before = model(
        observed=torch.randn(5, 6, 4),
        known_past=torch.randn(5, 6, 3),
        known_future=torch.randn(5, 2, 3),
    ).prediction
    loss = torch.nn.functional.mse_loss(before, target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_model.py -q
```

Expected: FAIL because the current `tft_model.py` exposes `TemporalFusionTransformerForecaster`, not `TFTRegressor`.

- [ ] **Step 3: Replace model implementation**

Replace `model/tft_model.py` with this compact regression architecture:

```python
from dataclasses import dataclass

import torch
from torch import nn


def resolve_torch_device(requested: str = "auto") -> torch.device:
    key = str(requested).strip().lower()
    if key == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if key == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested mps device is not available")
    return torch.device(key)


class GLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        value, gate = self.fc(values).chunk(2, dim=-1)
        return value * torch.sigmoid(gate)


class GRN(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.dropout = nn.Dropout(dropout)
        self.glu = GLU(d_out)
        self.norm = nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = self.skip(values)
        hidden = self.fc1(values)
        hidden = self.elu(hidden)
        hidden = self.fc2(hidden)
        hidden = self.dropout(hidden)
        hidden = self.glu(hidden)
        return self.norm(hidden + residual)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, n_features: int, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.n_features = int(n_features)
        self.weight_grn = GRN(self.n_features, d_ff, self.n_features, dropout)
        self.var_grns = nn.ModuleList([GRN(1, d_ff, d_model, dropout) for _ in range(self.n_features)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.softmax(self.weight_grn(values))
        transformed = []
        for idx in range(self.n_features):
            transformed.append(self.var_grns[idx](values[..., idx : idx + 1]))
        stacked = torch.stack(transformed, dim=2)
        selected = (stacked * weights.unsqueeze(-1)).sum(dim=2)
        return selected, weights


@dataclass(frozen=True, slots=True)
class TFTRegressionConfig:
    observed_size: int
    known_size: int
    horizon: int = 20
    d_model: int = 32
    nhead: int = 4
    n_layers: int = 1
    d_ff: int = 64
    dropout: float = 0.15


@dataclass(frozen=True, slots=True)
class TFTRegressionOutput:
    prediction: torch.Tensor
    past_weights: torch.Tensor
    future_weights: torch.Tensor
    attention: torch.Tensor


class TFTRegressor(nn.Module):
    def __init__(self, config: TFTRegressionConfig):
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if config.observed_size <= 0 or config.known_size <= 0:
            raise ValueError("observed_size and known_size must be positive")

        self.config = config
        past_features = int(config.observed_size + config.known_size)
        self.past_vsn = VariableSelectionNetwork(past_features, config.d_model, config.d_ff, config.dropout)
        self.future_vsn = VariableSelectionNetwork(config.known_size, config.d_model, config.d_ff, config.dropout)
        self.encoder = nn.LSTM(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )
        self.post = GRN(config.d_model, config.d_ff, config.d_model, config.dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        *,
        observed: torch.Tensor,
        known_past: torch.Tensor,
        known_future: torch.Tensor,
    ) -> TFTRegressionOutput:
        if observed.dim() != 3 or known_past.dim() != 3 or known_future.dim() != 3:
            raise ValueError("TFT inputs must be 3D tensors")
        if observed.shape[:2] != known_past.shape[:2]:
            raise ValueError("observed and known_past must share batch and lookback dimensions")
        if known_future.shape[1] != self.config.horizon:
            raise ValueError("known_future length must equal config.horizon")

        past_values = torch.cat([observed, known_past], dim=-1)
        encoded_input, past_weights = self.past_vsn(past_values)
        decoded_input, future_weights = self.future_vsn(known_future)
        encoded, state = self.encoder(encoded_input)
        decoded, _ = self.decoder(decoded_input, state)
        attended, attention = self.attention(
            query=decoded,
            key=encoded,
            value=encoded,
            need_weights=True,
            average_attn_weights=True,
        )
        fused = self.post(attended + decoded)
        prediction = self.head(fused[:, -1, :]).squeeze(-1)
        return TFTRegressionOutput(
            prediction=prediction,
            past_weights=past_weights,
            future_weights=future_weights,
            attention=attention,
        )
```

- [ ] **Step 4: Run model tests**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_model.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add model/tft_model.py tests/test_tft_model.py
git commit -m "Replace compact baseline with TFT regression model" -m "The production model now matches the approved TFT design: one market-state sequence, deterministic known calendar inputs, and a scalar regression prediction for SPY excess IEF return.

Constraint: Model must run on MacBook MPS through explicit device selection
Rejected: Retain classifier logits from others/tft | allocation needs return magnitude for position sizing
Confidence: medium
Scope-risk: moderate
Tested: uv run --extra dev pytest tests/test_tft_model.py -q
Not-tested: Full walk-forward training"
```

---

## Task 5: Implement TFT Walk-Forward Runner

**Files:**
- Replace: `model/tft_runner.py`
- Create: `tests/test_tft_runner.py`

- [ ] **Step 1: Write failing runner smoke test**

Create `tests/test_tft_runner.py`:

```python
from pathlib import Path

import numpy as np
import pandas as pd

from assetallocation.model.tft_runner import TFTAllocationRunner, TFTTrainingConfig
from assetallocation.model.walkforward import WalkForwardConfig


def test_tft_runner_writes_smoke_artifacts(tmp_path: Path) -> None:
    feature_dir = tmp_path / "feature"
    feature_dir.mkdir()
    idx = pd.bdate_range("2020-01-02", periods=90)
    features = pd.DataFrame(
        {
            "spy_ret_1d": np.sin(np.arange(90) / 10.0) / 100.0,
            "ief_ret_1d": np.cos(np.arange(90) / 10.0) / 100.0,
            "macro": np.linspace(-1.0, 1.0, 90),
            "risk": np.linspace(1.0, -1.0, 90),
        },
        index=idx,
    )
    targets = pd.DataFrame(
        {
            "target_spy_excess_ief_fwd_20d": features["spy_ret_1d"].rolling(5).sum().shift(-1),
        },
        index=idx,
    )
    features.to_parquet(feature_dir / "features.parquet", engine="pyarrow")
    targets.to_parquet(feature_dir / "targets.parquet", engine="pyarrow")

    runner = TFTAllocationRunner(
        feature_dir=feature_dir,
        output_dir=tmp_path / "results",
        walk_forward=WalkForwardConfig(train_window=50, test_window=10, step=10, purge_window=2),
        training=TFTTrainingConfig(
            lookback=10,
            horizon=5,
            max_epochs=1,
            batch_size=8,
            validation_window=8,
            min_train_sequences=8,
            device="cpu",
            rebalance_policies=("20b",),
        ),
    )

    result = runner.run()

    assert result.prediction_path.exists()
    assert result.weight_path.exists()
    assert result.fold_path.exists()
    assert result.diagnostic_path.exists()
    assert result.backtest.metrics_path.exists()
    assert pd.read_parquet(result.prediction_path).shape[0] > 0
```

- [ ] **Step 2: Run test and verify it fails**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_runner.py -q
```

Expected: FAIL because `TFTTrainingConfig` and the new runner contract do not exist yet.

- [ ] **Step 3: Replace runner implementation**

Replace `model/tft_runner.py` with an implementation that contains these concrete pieces:

```python
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from assetallocation.backtesting.engine import BacktestResult, TwoAssetBacktester
from assetallocation.backtesting.report import BacktestReportPaths, BacktestReportWriter

from .allocation import apply_rebalance_policy, score_to_two_asset_weights
from .runner import DEFAULT_TARGET, ModelRunResult
from .tft_dataset import make_supervised_tft_sequences
from .tft_model import TFTRegressionConfig, TFTRegressor, resolve_torch_device
from .walkforward import WalkForwardConfig
```

Because `model/runner.py` will be removed in a later task, copy the small shared dataclasses into `model/tft_runner.py` before deleting `runner.py`:

```python
DEFAULT_TARGET = "target_spy_excess_ief_fwd_20d"


@dataclass(frozen=True, slots=True)
class ModelRunResult:
    prediction_path: Path
    weight_path: Path
    fold_path: Path
    diagnostic_path: Path
    backtest: BacktestReportPaths
    evaluation: BacktestResult
```

Add training config:

```python
@dataclass(frozen=True, slots=True)
class TFTTrainingConfig:
    lookback: int = 60
    horizon: int = 20
    d_model: int = 32
    nhead: int = 4
    n_layers: int = 1
    d_ff: int = 64
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    max_epochs: int = 80
    batch_size: int = 64
    validation_window: int = 252
    min_train_sequences: int = 128
    early_stopping_patience: int = 10
    min_delta: float = 1e-5
    seed: int = 42
    device: str = "auto"
    score_scale: float = 10.0
    rebalance_policies: tuple[str, ...] = ("20b", "calendar_monthly", "weekly")
```

Implement a `TFTFoldForecaster` inside the same file:

```python
@dataclass(slots=True)
class TFTFoldForecaster:
    config: TFTTrainingConfig
    feature_columns_: list[str] | None = None
    fill_: pd.Series | None = None
    mean_: pd.Series | None = None
    std_: pd.Series | None = None
    target_mean_: float = 0.0
    target_std_: float = 1.0
    training_rows_: int = 0
    validation_rows_: int = 0
    best_iteration_: int = 0
    best_validation_loss_: float = float("nan")
    model_: TFTRegressor | None = None

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "TFTFoldForecaster":
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        device = resolve_torch_device(self.config.device)

        aligned = features.join(target.rename("__target__"), how="inner").dropna(subset=["__target__"])
        x = aligned.drop(columns=["__target__"]).astype(float)
        y = aligned["__target__"].astype(float)
        self.feature_columns_ = list(x.columns)
        self.fill_ = x.median().fillna(0.0)
        x = x.fillna(self.fill_)
        self.mean_ = x.mean()
        self.std_ = x.std(ddof=0).replace(0.0, 1.0)
        x = (x - self.mean_) / self.std_
        self.target_mean_ = float(y.mean())
        raw_target_std = float(y.std(ddof=0))
        self.target_std_ = raw_target_std if abs(raw_target_std) > 1e-12 else 1.0
        scaled_y = (y - self.target_mean_) / self.target_std_

        arrays = make_supervised_tft_sequences(
            x,
            scaled_y,
            lookback=self.config.lookback,
            horizon=self.config.horizon,
        )
        if len(arrays.targets) < self.config.min_train_sequences:
            raise ValueError("not enough TFT train sequences")

        train_arrays, valid_arrays = _split_validation(arrays, self.config.validation_window, self.config.min_train_sequences)
        self.training_rows_ = len(train_arrays.targets)
        self.validation_rows_ = len(valid_arrays.targets)

        model_config = TFTRegressionConfig(
            observed_size=len(arrays.feature_columns),
            known_size=len(arrays.known_columns),
            horizon=self.config.horizon,
            d_model=self.config.d_model,
            nhead=self.config.nhead,
            n_layers=self.config.n_layers,
            d_ff=self.config.d_ff,
            dropout=self.config.dropout,
        )
        self.model_ = TFTRegressor(model_config).to(device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        loss_fn = torch.nn.MSELoss()
        train_loader = _loader(train_arrays, self.config.batch_size, shuffle=True, seed=self.config.seed)
        valid_loader = _loader(valid_arrays, self.config.batch_size, shuffle=False, seed=self.config.seed)

        best_state = {key: value.detach().cpu().clone() for key, value in self.model_.state_dict().items()}
        best_loss = float("inf")
        best_epoch = 0
        stale_epochs = 0
        for epoch in range(1, self.config.max_epochs + 1):
            self.model_.train()
            for observed, known_past, known_future, batch_y in train_loader:
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model_(
                    observed=observed.to(device),
                    known_past=known_past.to(device),
                    known_future=known_future.to(device),
                ).prediction
                loss = loss_fn(prediction, batch_y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()

            current_loss = _evaluate_loss(self.model_, valid_loader or train_loader, loss_fn, device)
            if current_loss < best_loss - self.config.min_delta:
                best_loss = current_loss
                best_epoch = epoch
                stale_epochs = 0
                best_state = {key: value.detach().cpu().clone() for key, value in self.model_.state_dict().items()}
            else:
                stale_epochs += 1
                if self.validation_rows_ and stale_epochs >= self.config.early_stopping_patience:
                    break

        self.model_.load_state_dict(best_state)
        self.best_iteration_ = best_epoch
        self.best_validation_loss_ = float(best_loss)
        return self

    def predict_with_context(self, context_features: pd.DataFrame, prediction_index: pd.Index) -> pd.Series:
        if self.model_ is None or self.feature_columns_ is None or self.fill_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("forecaster must be fit before prediction")
        device = resolve_torch_device(self.config.device)
        x = context_features.loc[:, self.feature_columns_].astype(float).fillna(self.fill_)
        x = (x - self.mean_) / self.std_
        dummy_target = pd.Series(0.0, index=x.index, name="prediction_target")
        arrays = make_supervised_tft_sequences(
            x,
            dummy_target,
            lookback=self.config.lookback,
            horizon=self.config.horizon,
        )
        wanted = pd.DatetimeIndex(prediction_index)
        positions = [i for i, date in enumerate(arrays.target_index) if date in wanted]
        if not positions:
            return pd.Series(dtype=float, name="tft_prediction")

        observed = torch.as_tensor(arrays.observed[positions], device=device)
        known_past = torch.as_tensor(arrays.known_past[positions], device=device)
        known_future = torch.as_tensor(arrays.known_future[positions], device=device)
        dates = arrays.target_index[positions]
        self.model_.eval()
        values = []
        with torch.no_grad():
            for start in range(0, len(positions), self.config.batch_size):
                pred = self.model_(
                    observed=observed[start : start + self.config.batch_size],
                    known_past=known_past[start : start + self.config.batch_size],
                    known_future=known_future[start : start + self.config.batch_size],
                ).prediction
                values.append(pred.detach().cpu().numpy())
        out = np.concatenate(values) * self.target_std_ + self.target_mean_
        return pd.Series(out, index=dates, name="tft_prediction")
```

Add helper functions:

```python
def _loader(arrays, batch_size: int, *, shuffle: bool, seed: int):
    if len(arrays.targets) == 0:
        return None
    dataset = TensorDataset(
        torch.as_tensor(arrays.observed),
        torch.as_tensor(arrays.known_past),
        torch.as_tensor(arrays.known_future),
        torch.as_tensor(arrays.targets),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


def _evaluate_loss(model: TFTRegressor, loader, loss_fn, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for observed, known_past, known_future, target in loader:
            prediction = model(
                observed=observed.to(device),
                known_past=known_past.to(device),
                known_future=known_future.to(device),
            ).prediction
            loss = loss_fn(prediction, target.to(device))
            batch = int(target.shape[0])
            total += float(loss.detach().cpu()) * batch
            count += batch
    return total / max(count, 1)


def _split_validation(arrays, validation_window: int, min_train: int):
    from .tft_dataset import TFTSequenceArrays

    if validation_window <= 0 or len(arrays.targets) < min_train + validation_window:
        empty = TFTSequenceArrays(
            observed=arrays.observed[:0],
            known_past=arrays.known_past[:0],
            known_future=arrays.known_future[:0],
            targets=arrays.targets[:0],
            target_index=arrays.target_index[:0],
            feature_columns=arrays.feature_columns,
            known_columns=arrays.known_columns,
        )
        return arrays, empty
    split = len(arrays.targets) - validation_window
    train = TFTSequenceArrays(
        observed=arrays.observed[:split],
        known_past=arrays.known_past[:split],
        known_future=arrays.known_future[:split],
        targets=arrays.targets[:split],
        target_index=arrays.target_index[:split],
        feature_columns=arrays.feature_columns,
        known_columns=arrays.known_columns,
    )
    valid = TFTSequenceArrays(
        observed=arrays.observed[split:],
        known_past=arrays.known_past[split:],
        known_future=arrays.known_future[split:],
        targets=arrays.targets[split:],
        target_index=arrays.target_index[split:],
        feature_columns=arrays.feature_columns,
        known_columns=arrays.known_columns,
    )
    return train, valid
```

Implement `TFTAllocationRunner` using the same fold contract as the existing runner:

```python
@dataclass(slots=True)
class TFTAllocationRunner:
    feature_dir: Path
    output_dir: Path
    target_column: str = DEFAULT_TARGET
    walk_forward: WalkForwardConfig = WalkForwardConfig()
    training: TFTTrainingConfig = TFTTrainingConfig()

    def run(self) -> ModelRunResult:
        self.feature_dir = Path(self.feature_dir)
        self.output_dir = Path(self.output_dir)
        features = pd.read_parquet(self.feature_dir / "features.parquet", engine="pyarrow")
        targets = pd.read_parquet(self.feature_dir / "targets.parquet", engine="pyarrow")
        if self.target_column not in targets.columns:
            raise ValueError(f"missing target column: {self.target_column}")
        if not features.index.equals(targets.index):
            raise ValueError("features and targets must share the same index")

        predictions, folds, diagnostics = self._walk_forward_predict(features, targets[self.target_column])
        target_weights = score_to_two_asset_weights(predictions, scale=self.training.score_scale)
        primary_weights = apply_rebalance_policy(target_weights, policy="20b", interval=20)
        daily_returns = features.loc[:, ["spy_ret_1d", "ief_ret_1d"]].rename(
            columns={"spy_ret_1d": "SPY US Equity", "ief_ret_1d": "IEF US Equity"}
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = self.output_dir / "tft_predictions.parquet"
        weight_path = self.output_dir / "tft_weights.parquet"
        fold_path = self.output_dir / "folds.parquet"
        diagnostic_path = self.output_dir / "training_diagnostics.parquet"
        predictions.to_frame().to_parquet(prediction_path, engine="pyarrow")
        primary_weights.to_parquet(weight_path, engine="pyarrow")
        folds.to_parquet(fold_path, engine="pyarrow", index=False)
        diagnostics.to_parquet(diagnostic_path, engine="pyarrow", index=False)

        evaluation = self._write_backtests(target_weights, daily_returns, predictions)
        backtest = BacktestReportWriter(self.output_dir / "backtests").write("tft_20b", evaluation)
        return ModelRunResult(prediction_path, weight_path, fold_path, diagnostic_path, backtest, evaluation)
```

Add `_walk_forward_predict`, `_write_backtests`, `default_runner`, and `main` with the current fold fields:

```python
    def _walk_forward_predict(self, features: pd.DataFrame, target: pd.Series):
        config = self.walk_forward
        predictions = []
        fold_rows = []
        diagnostic_rows = []
        start = config.train_window
        fold = 0
        while start < len(features) - self.training.horizon:
            train_end = start - config.purge_window
            if train_end <= start - config.train_window:
                raise ValueError("purge_window leaves no train observations")
            test_end = min(start + config.test_window, len(features) - self.training.horizon)
            train_slice = slice(start - config.train_window, train_end)
            test_index = features.index[start:test_end]
            context_start = max(0, start - self.training.lookback + 1)
            context = features.iloc[context_start : test_end + self.training.horizon]
            model = TFTFoldForecaster(self.training).fit(features.iloc[train_slice], target.iloc[train_slice])
            predictions.append(model.predict_with_context(context, test_index))
            fold_rows.append(
                {
                    "fold": fold,
                    "train_start": features.index[start - config.train_window],
                    "train_end": features.index[train_end - 1],
                    "purge_start": features.index[train_end] if config.purge_window else pd.NaT,
                    "purge_end": features.index[start - 1] if config.purge_window else pd.NaT,
                    "test_start": features.index[start],
                    "test_end": features.index[test_end - 1],
                    "train_rows": train_end - (start - config.train_window),
                    "purge_rows": config.purge_window,
                    "test_rows": test_end - start,
                }
            )
            diagnostic_rows.append(
                {
                    "fold": fold,
                    "lookback": self.training.lookback,
                    "horizon": self.training.horizon,
                    "training_rows": model.training_rows_,
                    "validation_rows": model.validation_rows_,
                    "best_iteration": model.best_iteration_,
                    "best_validation_loss": model.best_validation_loss_,
                    "device": resolve_torch_device(self.training.device).type,
                }
            )
            fold += 1
            start += config.step

        prediction = pd.concat(predictions).sort_index().rename("tft_prediction") if predictions else pd.Series(dtype=float, name="tft_prediction")
        return prediction, pd.DataFrame(fold_rows), pd.DataFrame(diagnostic_rows)

    def _write_backtests(self, target_weights: pd.DataFrame, daily_returns: pd.DataFrame, predictions: pd.Series) -> BacktestResult:
        first_evaluation = None
        for policy in self.training.rebalance_policies:
            weights = apply_rebalance_policy(target_weights, policy=policy, interval=20)
            evaluation = TwoAssetBacktester().run(weights, daily_returns)
            evaluation.metrics["model"] = "tft"
            evaluation.metrics["rebalance_policy"] = str(policy)
            evaluation.metrics["target_column"] = self.target_column
            evaluation.metrics["purge_window"] = float(self.walk_forward.purge_window)
            evaluation.metrics["train_window"] = float(self.walk_forward.train_window)
            evaluation.metrics["test_window"] = float(self.walk_forward.test_window)
            evaluation.metrics["oos_start"] = predictions.index.min().date().isoformat() if len(predictions) else None
            evaluation.metrics["oos_end"] = predictions.index.max().date().isoformat() if len(predictions) else None
            evaluation.metrics["tft_params"] = asdict(self.training)
            run_name = f"tft_{policy}"
            BacktestReportWriter(self.output_dir / "backtests").write(run_name, evaluation)
            if first_evaluation is None:
                first_evaluation = evaluation
        if first_evaluation is None:
            raise ValueError("at least one rebalance policy is required")
        return first_evaluation


def default_runner() -> TFTAllocationRunner:
    root = Path(__file__).resolve().parents[1]
    return TFTAllocationRunner(
        feature_dir=root / "feature",
        output_dir=root / "results" / "tft",
    )


def main() -> None:
    result = default_runner().run()
    print(f"predictions={result.prediction_path}")
    print(f"weights={result.weight_path}")
    print(f"folds={result.fold_path}")
    print(f"diagnostics={result.diagnostic_path}")
    print(f"metrics={result.backtest.metrics_path}")
    for key, value in result.evaluation.metrics.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Remove stale import from runner snippet**

After copying `DEFAULT_TARGET` and `ModelRunResult` into `model/tft_runner.py`, remove this import from the file:

```python
from .runner import DEFAULT_TARGET, ModelRunResult
```

Expected: `model/tft_runner.py` no longer depends on `model/runner.py`.

- [ ] **Step 5: Run runner smoke test**

Run:

```powershell
uv run --extra dev pytest tests/test_tft_runner.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add model/tft_runner.py tests/test_tft_runner.py
git commit -m "Run TFT regression through walk-forward allocation" -m "The runner now trains compact TFT folds, predicts OOS SPY excess IEF returns, converts predictions to target weights, and writes separate backtests for 20B, monthly, and weekly policies.

Constraint: Full training is expected on MacBook MPS, but smoke tests must run on CPU
Rejected: Keep dependency on model.runner | runner.py is part of the removed baseline stack
Confidence: medium
Scope-risk: broad
Tested: uv run --extra dev pytest tests/test_tft_runner.py -q
Not-tested: Full MacBook MPS walk-forward training"
```

---

## Task 6: Remove Baseline Model Files And Update Model Map

**Files:**
- Delete: `model/ridge.py`
- Delete: `model/lightgbm_model.py`
- Delete: `model/lightgbm_runner.py`
- Delete: `model/runner.py`
- Modify: `model/MODEL_MAP.md`

- [ ] **Step 1: Delete baseline files**

Delete:

```text
model/ridge.py
model/lightgbm_model.py
model/lightgbm_runner.py
model/runner.py
```

- [ ] **Step 2: Replace model map**

Replace `model/MODEL_MAP.md` with:

```markdown
# assetallocation Model Map

## Scope

The production model stack is a compact TFT regression workflow for two-asset allocation between:

- `SPY US Equity`
- `IEF US Equity`

Imported stock-selection code under `others/` is reference material only. Production model code lives under `assetallocation/model`.

## Data Flow

```text
assetallocation/feature/features.parquet
assetallocation/feature/targets.parquet
        |
        v
purged walk-forward TFT regression
        |
        v
target_spy_excess_ief_fwd_20d prediction
        |
        v
SPY / IEF target weights
        |
        v
20-business-day rebalance policy
        |
        v
assetallocation/backtesting report
```

## Modules

- `tft_dataset.py`: builds one market-state sequence per decision date, with observed past features and deterministic known calendar features.
- `tft_model.py`: compact TFT regressor with variable selection, LSTM encoder/decoder, attention, and scalar regression head.
- `tft_runner.py`: purged walk-forward training, prediction, allocation, and backtest report orchestration.
- `allocation.py`: converts model scores into SPY/IEF weights and applies rebalance policies.
- `walkforward.py`: shared rolling split configuration.

## Default Contract

- Target: `target_spy_excess_ief_fwd_20d`
- Default rebalance policy: every 20 business days
- Comparison policies: calendar monthly and weekly
- Primary training device: MacBook PyTorch MPS when available, otherwise CPU
- First-pass model posture: compact model, early stopping, no CUDA requirement

## Current Limitations

- Transaction costs use the existing simple turnover-based backtester.
- Signal-threshold rebalancing is available as policy code but should not become the default before turnover and cost sensitivity are reviewed.
- Full model training should be run on the MacBook target environment, not the current Windows checkout.
```

- [ ] **Step 3: Search for stale imports**

Run:

```powershell
rg "Ridge|LightGBM|lightgbm|ridge|from \\.runner|model\\.runner"
```

Expected: no production-code references to deleted modules. Documentation references may remain only in old commits, not current files.

- [ ] **Step 4: Run tests**

Run:

```powershell
uv run --extra dev pytest tests -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add model tests pyproject.toml
git add -u model
git commit -m "Remove baseline models from TFT-first stack" -m "The repository now treats TFT regression as the only production model path. Ridge and LightGBM baselines are removed so future changes do not preserve or route through obsolete runners.

Constraint: User explicitly wants no baseline model stack
Rejected: Keep baseline files as dormant examples | dormant production-shaped code creates unclear execution paths
Confidence: high
Scope-risk: moderate
Tested: uv run --extra dev pytest tests -q"
```

---

## Task 7: MacBook MPS Verification

**Files:**
- No required code changes unless verification exposes a device-specific issue.

- [ ] **Step 1: Verify PyTorch MPS on MacBook**

Run on the MacBook:

```bash
uv run --extra dev python -c "import torch; print(torch.__version__); print(torch.backends.mps.is_available())"
```

Expected:

```text
<torch version>
True
```

If the second line is `False`, the runner should still work on CPU, but Mac GPU training is not active.

- [ ] **Step 2: Run tests on MacBook**

Run:

```bash
uv run --extra dev pytest tests -q
```

Expected: PASS.

- [ ] **Step 3: Run feature builder**

Run:

```bash
uv run python -m assetallocation.feature.builder
```

Expected output includes:

```text
features=<repo>/feature/features.parquet
targets=<repo>/feature/targets.parquet
```

- [ ] **Step 4: Run full TFT runner on MacBook**

Run:

```bash
uv run python -m assetallocation.model.tft_runner
```

Expected output includes:

```text
predictions=<repo>/results/tft/tft_predictions.parquet
weights=<repo>/results/tft/tft_weights.parquet
folds=<repo>/results/tft/folds.parquet
diagnostics=<repo>/results/tft/training_diagnostics.parquet
metrics=<repo>/results/tft/backtests/tft_20b/performance.json
```

- [ ] **Step 5: Inspect result artifacts**

Run:

```bash
uv run python -c "import pandas as pd; from pathlib import Path; root=Path.cwd(); print(pd.read_parquet(root/'results/tft/tft_predictions.parquet').shape); print(pd.read_json(root/'results/tft/backtests/tft_20b/performance.json', typ='series').to_string())"
```

Expected: prediction row count is greater than zero; performance JSON prints metrics including `total_return`, `sharpe`, `turnover`, and `rebalance_policy`.

- [ ] **Step 6: Commit verification-only doc update if needed**

If MacBook verification changes commands or notes in `model/MODEL_MAP.md`, commit those docs:

```bash
git add model/MODEL_MAP.md
git commit -m "Record MacBook TFT verification notes" -m "MacBook verification clarified the exact execution contract for the TFT-first model stack.

Constraint: Primary full-training environment is macOS with PyTorch MPS
Confidence: medium
Scope-risk: narrow
Tested: uv run python -m assetallocation.model.tft_runner"
```

---

## Final Verification

Before claiming implementation complete, run the strongest available verification for the current machine:

On this Windows checkout:

```powershell
uv run --extra dev pytest tests -q
```

On the MacBook target machine:

```bash
uv run --extra dev pytest tests -q
uv run python -m assetallocation.feature.builder
uv run python -m assetallocation.model.tft_runner
```

Completion evidence must include:

- changed files
- deleted baseline files
- tests run and result
- whether full MacBook MPS training was run
- generated result artifact paths
- any remaining risks, especially model overfitting and transaction-cost sensitivity

