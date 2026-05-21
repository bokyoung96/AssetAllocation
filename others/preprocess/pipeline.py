from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, Protocol, TypeVar

T = TypeVar("T")


class Pipeline(Protocol[T]):
    def build(self, **kwargs) -> T: ...
    def save(self, data: T, **kwargs) -> Any: ...
    def run(self, **kwargs) -> T: ...


class BasePipeline(ABC, Generic[T]):
    @abstractmethod
    def build(self, **kwargs) -> T:
        raise NotImplementedError

    @abstractmethod
    def save(self, data: T, **kwargs) -> Any:
        raise NotImplementedError

    def run(self, **kwargs) -> T:
        data = self.build(**kwargs)
        self.save(data, **kwargs)
        return data

