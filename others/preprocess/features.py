from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Type

import pandas as pd


class Feature:
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def add_feature(df: pd.DataFrame, name: str, values) -> pd.DataFrame:
    out = df.copy()
    if isinstance(values, pd.DataFrame):
        cols = pd.MultiIndex.from_product([[name], values.columns])
        vals = values.copy()
        vals.columns = cols
        out = pd.concat([out, vals], axis=1)
    elif isinstance(values, pd.Series):
        out[(name,)] = values
    else:
        vals = pd.DataFrame(values, index=df.index)
        cols = pd.MultiIndex.from_product([[name], vals.columns])
        vals.columns = cols
        out = pd.concat([out, vals], axis=1)
    return out


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    cls: Type[Feature]


@dataclass(frozen=True, slots=True)
class FeatureCatalog:
    specs: tuple[FeatureSpec, ...]

    @property
    def names(self) -> list[str]:
        return [spec.name for spec in self.specs]

    @property
    def mapping(self) -> Dict[str, Type[Feature]]:
        return {spec.name: spec.cls for spec in self.specs}

    def get(self, names: Iterable[str]) -> list[Feature]:
        mapping = self.mapping
        missing = [n for n in names if n not in mapping]
        if missing:
            raise ValueError(f"Unknown features: {sorted(missing)}")
        return [mapping[n]() for n in names]

