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
- Runtime options: `model/tft_config.json`

Run with the default config:

```bash
uv run python -m assetallocation.model.tft_runner
```

Run with an explicit config:

```bash
uv run python -m assetallocation.model.tft_runner model/tft_config.json
```

## Backtesting Path

The TFT runner uses the repository-local `backtesting` package:

- `assetallocation/backtesting/engine.py`: applies model weights to next-day SPY/IEF returns and transaction costs.
- `assetallocation/backtesting/report.py`: writes performance tables and graph files.
- `assetallocation/backtesting/plots.py`: creates equity, drawdown, weight, and summary charts.

Default output paths:

```text
assetallocation/results/tft/tft_predictions.parquet
assetallocation/results/tft/tft_weights.parquet
assetallocation/results/tft/folds.parquet
assetallocation/results/tft/training_diagnostics.parquet
assetallocation/results/tft/backtests/tft_20b/performance.json
assetallocation/results/tft/backtests/tft_20b/returns.parquet
assetallocation/results/tft/backtests/tft_20b/equity.parquet
assetallocation/results/tft/backtests/tft_20b/drawdown.parquet
assetallocation/results/tft/backtests/tft_20b/weights.parquet
assetallocation/results/tft/backtests/tft_20b/summary.png
```

## Current Limitations

- Transaction costs use the existing simple turnover-based backtester.
- Signal-threshold rebalancing is available as policy code but should not become the default before turnover and cost sensitivity are reviewed.
- Full model training should be run on the MacBook target environment, not the current Windows checkout.
