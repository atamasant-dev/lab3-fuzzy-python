"""Нечітка множина та лінгвістична змінна (N, T, X, G, M)."""
from __future__ import annotations

from typing import Dict

import numpy as np

from src.fuzzy_mf import MembershipFunction


class FuzzySet:
    """Нечітка множина = ім'я терма + функція належності."""

    def __init__(self, name: str, mf: MembershipFunction) -> None:
        self.name = name
        self.mf = mf

    def get_membership(self, x):
        return self.mf.evaluate(x)


class LinguisticVariable:
    """Лінгвістична змінна.

    N — ім'я (`name`), T — терм-множина (`terms`), X — універсальна множина
    [min_val, max_val], M — функції належності термів.
    """

    def __init__(self, name: str, min_val: float, max_val: float, unit: str = "") -> None:
        if min_val >= max_val:
            raise ValueError("min_val має бути меншим за max_val")
        self.name = name
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.unit = unit
        self.terms: Dict[str, FuzzySet] = {}

    def add_term(self, name: str, mf: MembershipFunction) -> None:
        self.terms[name] = FuzzySet(name, mf)

    def clamp(self, x: float) -> float:
        """Обмежує значення універсальною множиною (датчик може вийти за межі діапазону)."""
        return min(max(float(x), self.min_val), self.max_val)

    def fuzzify(self, x: float) -> Dict[str, float]:
        """Фазифікація: ступені належності чіткого значення до всіх термів."""
        x = self.clamp(x)
        return {name: fset.get_membership(x) for name, fset in self.terms.items()}

    def universe(self, resolution: int = 1001) -> np.ndarray:
        """Дискретизована універсальна множина (для графіків та центру ваги)."""
        return np.linspace(self.min_val, self.max_val, resolution)

    def membership_arrays(self, universe: np.ndarray) -> Dict[str, np.ndarray]:
        """Значення ФН усіх термів на заданій сітці."""
        return {name: np.asarray(fset.get_membership(universe)) for name, fset in self.terms.items()}
