from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Tuple


@dataclass(frozen=True)
class NormalizationRules:
    exempt_price: frozenset = field(
        default_factory=lambda: frozenset(
            {
                "price_z",
                "volz",
                "sto_k",
                "sto_d",
                "high52",
                "low52",
                "breakout",
                "rsi14",
            }
        )
    )
    boolean_flags: frozenset = field(default_factory=frozenset)
    categorical: frozenset = field(default_factory=frozenset)
    log1p_price: frozenset = field(
        default_factory=lambda: frozenset(
            {
                "turnover",
                "amihud",
                "pimpact",
                "volma20",
                "volma_r",
                "volshock",
                "m1_va",
                "m12_va",
            }
        )
    )

    @property
    def exempt(self) -> frozenset:
        return self.exempt_price | self.boolean_flags | self.categorical

    @property
    def log1p(self) -> frozenset:
        return self.log1p_price

    def classify(self, columns: Iterable, include_log1p: bool = False) -> Tuple[list, list]:
        to_norm, exempt, to_log = [], [], []
        seen = set()
        for col in columns:
            key = _key(col)
            if key in seen:
                continue
            seen.add(key)
            if key in self.exempt:
                exempt.append(col)
            else:
                to_norm.append(col)
            if include_log1p and key in self.log1p:
                to_log.append(col)
        if include_log1p:
            return to_norm, exempt, to_log
        return to_norm, exempt

    def get_normalize(self, columns: Iterable) -> list:
        to_norm, _ = self.classify(columns, include_log1p=False)
        return to_norm

    def get_exempt(self, columns: Iterable) -> list:
        _, exempt = self.classify(columns, include_log1p=False)
        return exempt

    def get_log1p(self, columns: Iterable) -> list:
        _, _, to_log = self.classify(columns, include_log1p=True)
        return to_log


def _key(col) -> str:
    if isinstance(col, tuple) and col:
        return str(col[0]).lower()
    return str(col).lower()


DEFAULT_RULES = NormalizationRules()


def get_normalize(columns: Iterable) -> list:
    return DEFAULT_RULES.get_normalize(columns)


def get_exempt(columns: Iterable) -> list:
    return DEFAULT_RULES.get_exempt(columns)


def get_log1p(columns: Iterable) -> list:
    return DEFAULT_RULES.get_log1p(columns)


def classify(columns: Iterable, include_log1p: bool = False) -> Tuple[list, list]:
    return DEFAULT_RULES.classify(columns, include_log1p=include_log1p)
