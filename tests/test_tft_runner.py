from pathlib import Path
import json

import numpy as np
import pandas as pd

from assetallocation.model.tft_runner import TFTAllocationRunner, TFTTrainingConfig, load_config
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
            show_progress=False,
        ),
    )

    result = runner.run()

    assert result.prediction_path.exists()
    assert result.weight_path.exists()
    assert result.fold_path.exists()
    assert result.diagnostic_path.exists()
    assert result.backtest.metrics_path.exists()
    assert pd.read_parquet(result.prediction_path).shape[0] > 0


def test_load_config_uses_json_values_and_dataclass_defaults(tmp_path: Path) -> None:
    path = tmp_path / "tft_config.json"
    path.write_text(
        json.dumps(
            {
                "target_column": "target_spy_excess_ief_fwd_20d",
                "walk_forward": {
                    "train_window": 100,
                    "test_window": 20,
                    "step": 10,
                    "purge_window": 5,
                },
                "training": {
                    "lookback": 15,
                    "horizon": 5,
                    "device": "cpu",
                    "rebalance_policies": ["20b"],
                    "show_progress": False,
                },
            }
        ),
        encoding="utf-8",
    )

    target_column, walk_forward, training = load_config(path)

    assert target_column == "target_spy_excess_ief_fwd_20d"
    assert walk_forward.train_window == 100
    assert walk_forward.test_window == 20
    assert walk_forward.step == 10
    assert walk_forward.purge_window == 5
    assert training.lookback == 15
    assert training.horizon == 5
    assert training.device == "cpu"
    assert training.rebalance_policies == ("20b",)
    assert training.show_progress is False
    assert training.d_model == TFTTrainingConfig().d_model
