"""Функції належності: трикутна та трапецієподібна."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence, Tuple, Union

import numpy as np

Number = Union[float, np.ndarray]


def _trapezoid(x: Number, a: float, b: float, c: float, d: float) -> Number:
    """Універсальна трапеція (a <= b <= c <= d) для скаляра або масиву.

    Коректно обробляє «плечі» (a == b або c == d): у такому разі відповідний
    фронт вертикальний, і на самому краю ступінь належності дорівнює 1.
    """
    x = np.asarray(x, dtype=float)
    if b > a:
        rise = np.clip((x - a) / (b - a), 0.0, 1.0)
    else:
        rise = (x >= b).astype(float)
    if d > c:
        fall = np.clip((d - x) / (d - c), 0.0, 1.0)
    else:
        fall = (x <= c).astype(float)
    mu = np.minimum(rise, fall)
    return float(mu) if mu.ndim == 0 else mu


class MembershipFunction(ABC):
    """Абстрактна функція належності μ(x) -> [0, 1]."""

    @abstractmethod
    def evaluate(self, x: Number) -> Number:
        """Ступінь належності для скаляра або numpy-масиву."""

    @property
    @abstractmethod
    def params(self) -> Tuple[float, ...]:
        """Параметри функції (для виводу у звіт та на графіки)."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}{self.params}"


class TriangularMF(MembershipFunction):
    """Трикутна функція: 0 при x <= a та x >= c, 1 у вершині b."""

    def __init__(self, a: float, b: float, c: float) -> None:
        if not a <= b <= c or a == c:
            raise ValueError(f"Трикутна ФН потребує a <= b <= c, a < c; отримано {(a, b, c)}")
        self.a, self.b, self.c = float(a), float(b), float(c)

    def evaluate(self, x: Number) -> Number:
        return _trapezoid(x, self.a, self.b, self.b, self.c)

    @property
    def params(self) -> Tuple[float, ...]:
        return (self.a, self.b, self.c)


class TrapezoidalMF(MembershipFunction):
    """Трапецієподібна функція: плато [b, c], фронти [a, b] та [c, d]."""

    def __init__(self, a: float, b: float, c: float, d: float) -> None:
        if not a <= b <= c <= d or a == d:
            raise ValueError(f"Трапеція потребує a <= b <= c <= d, a < d; отримано {(a, b, c, d)}")
        self.a, self.b, self.c, self.d = float(a), float(b), float(c), float(d)

    def evaluate(self, x: Number) -> Number:
        return _trapezoid(x, self.a, self.b, self.c, self.d)

    @property
    def params(self) -> Tuple[float, ...]:
        return (self.a, self.b, self.c, self.d)


def create_mf(kind: str, params: Sequence[float]) -> MembershipFunction:
    """Фабрика: створює функцію належності за типом із YAML-конфігурації."""
    kind = kind.lower()
    if kind == "triangular":
        return TriangularMF(*params)
    if kind == "trapezoidal":
        return TrapezoidalMF(*params)
    raise ValueError(f"Невідомий тип функції належності: {kind!r}")
