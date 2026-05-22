# TFT Regression Asset Allocation Design

## Goal

Replace the current baseline model stack with one assetallocation-specific TFT regression workflow that predicts the 20-trading-day forward SPY excess return over IEF, converts that score into SPY/IEF weights, and evaluates the result through the existing two-asset backtesting report.

## Current Context

The repository already has a clean assetallocation data contract:

- `feature/features.parquet`: daily decision-date features, indexed by date, currently 6,883 rows x 122 columns.
- `feature/targets.parquet`: forward targets aligned to the same date index, including `target_spy_excess_ief_fwd_20d`.
- `backtesting/`: two-asset backtest and report writers for SPY/IEF weights.
- `model/allocation.py`: score-to-weight conversion and rebalance helpers.

The `others/` directory is an imported snapshot from another repository. Its `transformer` and `tft` implementations were designed for cross-sectional stock selection with asset panels, universe masks, static asset/sector embeddings, classification heads, and score/rank post-processing. Those assumptions do not match this repository's two-asset allocation objective.

## Architecture

The production model path will live in `model/`, not in `others/`.

`others/tft` remains a reference implementation. The new implementation will reuse the useful TFT building blocks conceptually:

- `GLU`
- `GRN`
- variable selection network
- LSTM encoder/decoder
- attention over the historical window
- optional interpretability outputs for feature weights and attention

The new implementation will remove imported-repo assumptions that do not apply:

- no cross-sectional `Panel` shaped by asset
- no universe mask
- no asset ID embedding
- no sector embedding
- no stock-selection rank or top-percent filtering
- no classification logits as the primary output

The new model will operate on one market-state sample per decision date:

```text
features[t-lookback+1 ... t] -> TFTRegressor -> predicted target_spy_excess_ief_fwd_20d[t]
```

## Data Flow

```text
feature/features.parquet
feature/targets.parquet
        |
        v
TFT supervised sequence dataset
        |
        v
purged walk-forward training and OOS prediction
        |
        v
tft_predictions.parquet
        |
        v
score_to_two_asset_weights
        |
        v
rebalance policy
        |
        v
assetallocation/backtesting report
```

Each supervised sample uses:

- observed past features: `features.loc[t-lookback+1:t]`
- known calendar features: deterministic date features for past and forecast horizon
- target: `targets.loc[t, "target_spy_excess_ief_fwd_20d"]`

The model must not use target-side future market data as known future input. Only deterministic calendar features are allowed in the decoder horizon.

## Target And Objective

The first production target is regression on:

```text
target_spy_excess_ief_fwd_20d
```

This preserves the current allocation interpretation:

- positive prediction means tilt toward SPY
- negative prediction means tilt toward IEF
- larger magnitude means stronger tilt, subject to clipping and policy constraints

Classification is intentionally deferred. It loses return magnitude and would require extra calibration before converting probabilities into position sizes.

## Rebalance Policy

The target horizon is 20 trading days, so the default backtest policy should match that horizon.

Primary policy:

- `20B fixed rebalance`: rebalance every 20 trading days from the first available OOS prediction date.

Comparison policies:

- `calendar_monthly`: rebalance on calendar month end or the nearest available trading day.
- `weekly`: rebalance weekly as a sensitivity check, not as the default.

Later policy:

- `signal_threshold`: rebalance only when the target SPY weight changes by a configured threshold or when the score exits a neutral band. This should be evaluated with turnover and transaction costs before becoming a default policy.

The runner should write separate backtest outputs per policy so the same prediction series can be evaluated consistently:

```text
results/tft/backtests/tft_20b/
results/tft/backtests/tft_calendar_monthly/
results/tft/backtests/tft_weekly/
```

## Files

The intended model directory after implementation:

```text
model/
  allocation.py
  tft_dataset.py
  tft_model.py
  tft_runner.py
  walkforward.py
  __init__.py
```

Baseline model files become removal candidates:

```text
model/ridge.py
model/lightgbm_model.py
model/lightgbm_runner.py
model/runner.py
```

The existing `model/tft_dataset.py`, `model/tft_model.py`, and `model/tft_runner.py` may be replaced rather than incrementally patched, because the goal is to stop treating the current compact transformer baseline as the production model.

## Execution Environment

The completed code is expected to run primarily on a MacBook. The project should therefore define PyTorch for macOS/Apple Silicon first, using the standard PyPI `torch` package and the PyTorch MPS backend for GPU acceleration.

PyTorch's current macOS installation guidance uses pip-installed binaries, and its MPS documentation describes moving tensors and modules to `torch.device("mps")` when MPS is available. The runner should implement explicit device selection:

```python
def resolve_torch_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("requested mps device is not available")
    return torch.device(requested)
```

Default behavior:

- `device="auto"` in config.
- On Apple Silicon with a working PyTorch MPS build, train and infer on `mps`.
- On unsupported Macs or CI, fall back to `cpu`.
- Do not require CUDA for the primary workflow.
- Keep tensors, model parameters, loss inputs, and prediction batches on the resolved device consistently.
- Save model artifacts through CPU-compatible `state_dict` loading/saving so checkpoints can be inspected or resumed across devices.

The current Windows checkout is not the target training machine. It should be used for code inspection and lightweight validation only. Full model training, GPU behavior, and performance-producing backtests should be verified on the MacBook after implementation. The repository currently lacks `pyproject.toml`, `requirements.txt`, or another durable dependency declaration. Local `python` resolves to the Windows Store alias in the current Windows checkout, so direct `python` commands are not reliable here.

Implementation should add a project-level Python environment definition, preferably `pyproject.toml` for `uv`, covering at least:

- `pandas`
- `pyarrow`
- `numpy`
- `torch>=2.3,<3`
- `matplotlib`
- any existing backtest/report dependencies used by the repository

Expected execution shape:

```bash
uv run python -m assetallocation.feature.builder
uv run python -m assetallocation.model.tft_runner
```

MPS verification command for the MacBook:

```bash
uv run python -c "import torch; print(torch.__version__); print(torch.backends.mps.is_available())"
```

If the package import name is not currently configured for `assetallocation`, the implementation must either add packaging metadata or adjust the command contract consistently.

## Model Size

The first TFT should be intentionally lightweight because the usable dataset is small for deep learning:

- about 6,883 daily rows before dropping rows lost to lookback, missing IEF history, and missing forward targets
- one supervised sample per decision date, not thousands of assets per date
- purged walk-forward folds with roughly five years of train data per fold

This favors a compact model over a large TFT. Initial defaults should prefer:

- lookback near the target horizon family, for example 60 trading days rather than 252
- `d_model=16` or `32`
- `nhead=2` or `4`, only when divisible by `d_model`
- `n_layers=1`
- moderate dropout and weight decay
- early stopping on an in-sample validation tail
- clipped or standardized regression targets during training

The goal is not to maximize model capacity in the first pass. The goal is to verify that the TFT architecture can learn a stable allocation signal without overfitting the limited walk-forward training windows.

## Testing And Verification

The implementation should verify:

- feature and target indexes must match
- sequence windows do not include future target information
- samples with missing target values are excluded
- insufficient lookback rows are skipped
- model predictions preserve decision-date indexes
- 20B rebalance holds weights constant between scheduled rebalance dates
- monthly and weekly policies produce deterministic, separately named backtest outputs
- runner writes predictions, weights, folds, diagnostics, and backtest artifacts

Minimum verification commands:

On the MacBook:

```bash
uv run python -m assetallocation.feature.builder
uv run python -m assetallocation.model.tft_runner
```

In this Windows checkout, verification may stop at dependency-free checks and `uv`-based import/smoke checks if PyTorch or a real Python interpreter is unavailable. If full training is slow on the MacBook, implementation should include a small smoke-test configuration with a reduced epoch count and limited folds, while keeping the default production config explicit.

## Out Of Scope

- adopting `others/transformer` as a direct dependency
- preserving ridge or LightGBM as baseline runners
- building a stock-selection universe or MFD rank pipeline
- adding transaction costs in the first pass
- optimizing rebalance thresholds before the fixed 20B policy is working
