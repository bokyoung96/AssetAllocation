from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .model.groups import feature_order


TFT_DIR = Path(__file__).resolve().parents[1]
GRADS_DIR = TFT_DIR.parent
DEFAULT_CONFIG_PATH = TFT_DIR / "config" / "config.json"
DEFAULT_KNOWN_FEATURES: tuple[str, ...] = (
    "dow_sin",
    "dow_cos",
    "mon_sin",
    "mon_cos",
    "day_sin",
    "day_cos",
    "is_month_end",
    "is_month_start",
)
DEFAULT_STATIC_LEVELS: tuple[str, ...] = (
    "sector",
    "industry_group",
    "industry",
    "sub_industry",
)


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base / path).resolve()


def resolve_config_path(config_path: Optional[Path]) -> Path:
    if config_path is not None:
        return Path(config_path)
    return DEFAULT_CONFIG_PATH


@dataclass(frozen=True)
class TFTConfig:
    mode: str
    batch_size: int
    max_epoch: int
    lr: float
    lookback: int
    stride: int
    horizon: int
    min_assets: int
    min_assets_floor: int
    min_assets_ratio: float
    min_valid: float
    rolling_train_years: int
    rolling_test_years: int
    rolling_step_years: int
    d_model: int
    nhead: int
    n_layers: int
    d_ff: int
    drop: float
    observed_features: Tuple[str, ...]
    known_features: Tuple[str, ...]
    static_levels: Tuple[str, ...]
    universe_path: Path
    sector_path: Path
    norm: str
    norm_scope: str
    label_type: str
    threshold: float
    cache_dir: Path
    features_dir: Path
    features_file: str
    output_dir: Path
    checkpoint_dir: Path
    score_dir: Path

    @property
    def features(self) -> Tuple[str, ...]:
        # Backward-compat alias for existing callers.
        return self.observed_features


class TFTParams:
    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = resolve_config_path(config_path)
        with self.config_path.open("r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

    def get_config(self, mode: str = "TEST", timeframe: str = "MEDIUM") -> TFTConfig:
        mode_cfg = self.config["mode_configs"][mode]
        tf_cfg = self.config["timeframe_configs"][timeframe]
        model_cfg = tf_cfg["model"]
        rolling_cfg = self.config.get("rolling", {})

        cache_dir = _resolve(GRADS_DIR, self.config.get("cache_dir", "DATA/tft"))
        features_dir = _resolve(GRADS_DIR, self.config.get("features_dir", "DATA/processed/features"))
        universe_path = _resolve(GRADS_DIR, self.config.get("universe_path", "DATA/processed/univ/sedol_daily.parquet"))
        sector_path = _resolve(GRADS_DIR, self.config.get("sector_path", "DATA/processed/sector/gics.parquet"))
        output_dir = _resolve(TFT_DIR, self.config.get("output_dir", "artifacts/out"))
        checkpoint_dir = _resolve(TFT_DIR, self.config.get("checkpoint_dir", "artifacts/models"))
        score_dir = _resolve(TFT_DIR, self.config.get("score_dir", "artifacts/score"))
        min_assets_floor = int(self.config.get("min_assets_floor", 190))
        min_assets_ratio = float(self.config.get("min_assets_ratio", 0.25))

        observed_features = tuple(self.config.get("observed_features", self.config.get("features", [])))
        if not observed_features:
            raise ValueError("No observed features configured (set 'observed_features' or 'features').")
        known_features = tuple(self.config.get("known_features", DEFAULT_KNOWN_FEATURES))
        static_levels = tuple(self.config.get("static_levels", DEFAULT_STATIC_LEVELS))

        return TFTConfig(
            mode=f"{mode_cfg['mode']}_{timeframe.lower()}",
            batch_size=int(mode_cfg["batch_size"]),
            max_epoch=int(mode_cfg["max_epoch"]),
            lr=float(mode_cfg["lr"]),
            lookback=int(tf_cfg["lookback"]),
            stride=int(tf_cfg["stride"]),
            horizon=int(tf_cfg["horizon"]),
            min_assets=int(tf_cfg["min_assets"]),
            min_assets_floor=min_assets_floor,
            min_assets_ratio=min_assets_ratio,
            min_valid=float(tf_cfg.get("min_valid", 0.95)),
            rolling_train_years=int(rolling_cfg.get("train_years", 5)),
            rolling_test_years=int(rolling_cfg.get("test_years", 1)),
            rolling_step_years=int(rolling_cfg.get("step_years", 1)),
            d_model=int(model_cfg["d_model"]),
            nhead=int(model_cfg["nhead"]),
            n_layers=int(model_cfg["n_layers"]),
            d_ff=int(model_cfg["d_ff"]),
            drop=float(model_cfg["drop"]),
            observed_features=observed_features,
            known_features=known_features,
            static_levels=static_levels,
            universe_path=universe_path,
            sector_path=sector_path,
            norm=str(self.config.get("norm", "none")),
            norm_scope=str(self.config.get("norm_scope", "full")),
            label_type=str(self.config.get("label_type", "classification")),
            threshold=float(self.config.get("threshold", 0.0)),
            cache_dir=cache_dir,
            features_dir=features_dir,
            features_file=str(self.config.get("features_file", "features_price.parquet")),
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            score_dir=score_dir,
        )

    def validate_features(self, observed_features: Tuple[str, ...], known_features: Optional[Tuple[str, ...]] = None) -> None:
        feats = tuple(observed_features)
        expected = tuple(feature_order(False))
        if feats != expected:
            raise ValueError(
                "tft feature order mismatch: config features must exactly match feature_order(False)."
            )
        if any(str(f).startswith("bm_") for f in feats):
            raise ValueError("bm_* features are not supported in this TFT setup.")
        known = tuple(DEFAULT_KNOWN_FEATURES if known_features is None else known_features)
        unsupported = [k for k in known if k not in DEFAULT_KNOWN_FEATURES]
        if unsupported:
            raise ValueError(f"Unsupported known_features: {unsupported}.")

    @property
    def modes(self) -> List[str]:
        return list(self.config["mode_configs"].keys())

    @property
    def timeframes(self) -> List[str]:
        return list(self.config["timeframe_configs"].keys())


def build_name(
    mode: str,
    train_years: int,
    test_years: int,
    *,
    lookback: int | None = None,
    horizon: int | None = None,
) -> str:
    base = f"tft_{mode.lower()}"
    if lookback is not None and horizon is not None:
        base = f"{base}_lb{int(lookback)}_hz{int(horizon)}"
    return f"{base}_{int(train_years)}_{int(test_years)}"
