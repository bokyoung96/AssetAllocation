from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, unique


@unique
class ScoreSource(str, Enum):
    TRANSFORMER = "transformer"
    TFT = "tft"

    @classmethod
    def parse(cls, value: str | "ScoreSource" | None, *, default: "ScoreSource") -> "ScoreSource":
        if isinstance(value, cls):
            return value
        if value is None:
            return default
        key = str(value).strip().lower()
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(x.value for x in cls)
            raise ValueError(f"Unsupported score_source: {value!r}. Use one of: {allowed}.") from exc


@unique
class StrategyKey(str, Enum):
    MFD = "mfd"
    TFT = "tft"

    @classmethod
    def parse(cls, value: str | "StrategyKey" | None, *, default: "StrategyKey") -> "StrategyKey":
        if isinstance(value, cls):
            return value
        if value is None:
            return default
        key = str(value).strip().lower()
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(x.value for x in cls)
            raise ValueError(f"Unsupported strategy: {value!r}. Use one of: {allowed}.") from exc


@dataclass(frozen=True)
class StrategyProfile:
    key: StrategyKey
    source: ScoreSource
    tag_template: str
    default_pct: int = 100

    def score_tag(self, pct: int | None = None) -> str:
        value = self.default_pct if pct is None else int(pct)
        if value <= 0:
            raise ValueError("pct must be > 0.")
        return self.tag_template.format(pct=value)


DEFAULT_SCORE_SOURCE = ScoreSource.TRANSFORMER
DEFAULT_STRATEGY = StrategyKey.MFD

DEFAULT_SCORE_TAG_BY_SOURCE: dict[ScoreSource, str] = {
    ScoreSource.TRANSFORMER: "mfd_100",
    ScoreSource.TFT: "tft_score_100",
}

STRATEGY_PROFILES: dict[StrategyKey, StrategyProfile] = {
    StrategyKey.MFD: StrategyProfile(
        key=StrategyKey.MFD,
        source=ScoreSource.TRANSFORMER,
        tag_template="mfd_{pct}",
        default_pct=100,
    ),
    StrategyKey.TFT: StrategyProfile(
        key=StrategyKey.TFT,
        source=ScoreSource.TFT,
        tag_template="tft_score_{pct}",
        default_pct=100,
    ),
}


def default_score_tag(source: str | ScoreSource | None = None) -> str:
    src = ScoreSource.parse(source, default=DEFAULT_SCORE_SOURCE)
    return DEFAULT_SCORE_TAG_BY_SOURCE[src]


def strategy_profile(strategy: str | StrategyKey | None = None) -> StrategyProfile:
    key = StrategyKey.parse(strategy, default=DEFAULT_STRATEGY)
    return STRATEGY_PROFILES[key]
