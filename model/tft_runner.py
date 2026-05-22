import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from assetallocation.backtesting.engine import BacktestResult, TwoAssetBacktester
from assetallocation.backtesting.report import BacktestReportPaths, BacktestReportWriter

from .allocation import apply_rebalance_policy, score_to_two_asset_weights
from .tft_dataset import TFTSequenceArrays, make_supervised_tft_sequences
from .tft_model import TFTRegressionConfig, TFTRegressor, resolve_torch_device
from .walkforward import WalkForwardConfig


DEFAULT_TARGET = "target_spy_excess_ief_fwd_20d"
DEFAULT_CONFIG_PATH = Path(__file__).with_name("tft_config.json")


@dataclass(frozen=True, slots=True)
class ModelRunResult:
    prediction_path: Path
    weight_path: Path
    fold_path: Path
    diagnostic_path: Path
    backtest: BacktestReportPaths
    evaluation: BacktestResult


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
    show_progress: bool = True


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> tuple[str, WalkForwardConfig, TFTTrainingConfig]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    target_column = str(raw.get("target_column", DEFAULT_TARGET))
    walk_forward = WalkForwardConfig(**_known_options(WalkForwardConfig, raw.get("walk_forward", {})))
    training_options = _known_options(TFTTrainingConfig, raw.get("training", {}))
    if "rebalance_policies" in training_options:
        training_options["rebalance_policies"] = tuple(training_options["rebalance_policies"])
    training = TFTTrainingConfig(**training_options)
    return target_column, walk_forward, training


def _known_options(config_type, values: dict[str, object]) -> dict[str, object]:
    names = {field.name for field in fields(config_type)}
    return {key: value for key, value in dict(values).items() if key in names}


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
        if aligned.empty:
            raise ValueError("cannot fit TFT without target observations")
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

        train_arrays, valid_arrays = _split_validation(
            arrays,
            validation_window=self.config.validation_window,
            min_train=self.config.min_train_sequences,
        )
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
        epochs = tqdm(
            range(1, self.config.max_epochs + 1),
            desc="tft epochs",
            leave=False,
            disable=not self.config.show_progress,
        )
        for epoch in epochs:
            self.model_.train()
            if train_loader is None:
                raise ValueError("not enough TFT train sequences")
            train_batches = tqdm(
                train_loader,
                desc=f"train epoch {epoch}",
                leave=False,
                disable=not self.config.show_progress,
            )
            for observed, known_past, known_future, batch_y in train_batches:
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
                train_batches.set_postfix(loss=f"{float(loss.detach().cpu()):.6f}")

            current_loss = _evaluate_loss(self.model_, valid_loader or train_loader, loss_fn, device)
            epochs.set_postfix(val_loss=f"{current_loss:.6f}", best=f"{best_loss:.6f}")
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
        if self.model_ is None or self.feature_columns_ is None:
            raise RuntimeError("forecaster must be fit before prediction")
        if self.fill_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("forecaster normalization state is missing")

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
        wanted = set(pd.DatetimeIndex(prediction_index))
        positions = [i for i, date in enumerate(arrays.target_index) if date in wanted]
        if not positions:
            return pd.Series(dtype=float, name="tft_prediction")

        self.model_.eval()
        values = []
        dates = arrays.target_index[positions]
        with torch.no_grad():
            batches = range(0, len(positions), self.config.batch_size)
            for start in tqdm(
                batches,
                desc="predict batches",
                leave=False,
                disable=not self.config.show_progress,
            ):
                batch_positions = positions[start : start + self.config.batch_size]
                observed = torch.as_tensor(arrays.observed[batch_positions], device=device)
                known_past = torch.as_tensor(arrays.known_past[batch_positions], device=device)
                known_future = torch.as_tensor(arrays.known_future[batch_positions], device=device)
                pred = self.model_(observed=observed, known_past=known_past, known_future=known_future).prediction
                values.append(pred.detach().cpu().numpy())
        out = np.concatenate(values) * self.target_std_ + self.target_mean_
        return pd.Series(out, index=dates, name="tft_prediction")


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

        backtest, evaluation = self._write_backtests(target_weights, daily_returns, predictions)
        return ModelRunResult(prediction_path, weight_path, fold_path, diagnostic_path, backtest, evaluation)

    def _walk_forward_predict(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
        config = self.walk_forward
        predictions: list[pd.Series] = []
        fold_rows: list[dict[str, object]] = []
        diagnostic_rows: list[dict[str, object]] = []
        start = config.train_window
        fold = 0
        total_folds = max(0, int(np.ceil((len(features) - self.training.horizon - start) / config.step)))
        fold_iter = tqdm(
            range(total_folds),
            desc="walk-forward folds",
            disable=not self.training.show_progress,
        )
        for _ in fold_iter:
            if start >= len(features) - self.training.horizon:
                break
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
            fold_iter.set_postfix(
                fold=fold,
                train=str(features.index[start - config.train_window].date()),
                test=str(features.index[start].date()),
            )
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

        prediction = (
            pd.concat(predictions).sort_index().rename("tft_prediction")
            if predictions
            else pd.Series(dtype=float, name="tft_prediction")
        )
        return prediction, pd.DataFrame(fold_rows), pd.DataFrame(diagnostic_rows)

    def _write_backtests(
        self,
        target_weights: pd.DataFrame,
        daily_returns: pd.DataFrame,
        predictions: pd.Series,
    ) -> tuple[BacktestReportPaths, BacktestResult]:
        first_backtest = None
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
            backtest = BacktestReportWriter(self.output_dir / "backtests").write(f"tft_{policy}", evaluation)
            if first_evaluation is None:
                first_backtest = backtest
                first_evaluation = evaluation
        if first_backtest is None or first_evaluation is None:
            raise ValueError("at least one rebalance policy is required")
        return first_backtest, first_evaluation


def _loader(arrays: TFTSequenceArrays, batch_size: int, *, shuffle: bool, seed: int) -> DataLoader | None:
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


def _evaluate_loss(
    model: TFTRegressor,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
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


def _split_validation(
    arrays: TFTSequenceArrays,
    *,
    validation_window: int,
    min_train: int,
) -> tuple[TFTSequenceArrays, TFTSequenceArrays]:
    if validation_window <= 0 or len(arrays.targets) < min_train + validation_window:
        empty = _slice_arrays(arrays, slice(0, 0))
        return arrays, empty
    split = len(arrays.targets) - validation_window
    return _slice_arrays(arrays, slice(0, split)), _slice_arrays(arrays, slice(split, None))


def _slice_arrays(arrays: TFTSequenceArrays, rows: slice) -> TFTSequenceArrays:
    return TFTSequenceArrays(
        observed=arrays.observed[rows],
        known_past=arrays.known_past[rows],
        known_future=arrays.known_future[rows],
        targets=arrays.targets[rows],
        target_index=arrays.target_index[rows],
        feature_columns=arrays.feature_columns,
        known_columns=arrays.known_columns,
    )


def default_runner(config_path: Path | str = DEFAULT_CONFIG_PATH) -> TFTAllocationRunner:
    root = Path(__file__).resolve().parents[1]
    target_column, walk_forward, training = load_config(config_path)
    return TFTAllocationRunner(
        feature_dir=root / "feature",
        output_dir=root / "results" / "tft",
        target_column=target_column,
        walk_forward=walk_forward,
        training=training,
    )


def main() -> None:
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    result = default_runner(config_path).run()
    print(f"predictions={result.prediction_path}")
    print(f"weights={result.weight_path}")
    print(f"folds={result.fold_path}")
    print(f"diagnostics={result.diagnostic_path}")
    print(f"metrics={result.backtest.metrics_path}")
    for key, value in result.evaluation.metrics.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
