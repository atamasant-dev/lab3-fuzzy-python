"""Двигуни нечіткого виводу: Мамдані (центр ваги) та Такагі-Сугено (TSK 1-го порядку)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np

from src.fuzzy_rules import RuleBase
from src.fuzzy_set import LinguisticVariable

EPS = 1e-12  # правило вважається активним, якщо його вага > EPS


@dataclass
class InferenceResult:
    """Результат одного виклику нечіткого виводу."""

    crisp: float                                   # чітке значення на виході
    active_rules: int                              # кількість правил із вагою > 0
    firing: Dict[str, float]                       # ваги w_i усіх правил
    memberships: Dict[str, Dict[str, float]] = field(default_factory=dict)
    aggregated: Optional[np.ndarray] = None        # акумульована нечітка множина (Мамдані)
    rule_outputs: Dict[str, float] = field(default_factory=dict)  # y_i правил (Сугено)


class FuzzyEngine(ABC):
    """Спільна частина: фазифікація та обчислення ваг правил."""

    def __init__(self, inputs: Mapping[str, LinguisticVariable],
                 output: LinguisticVariable, rule_base: RuleBase, t_norm: str = "min") -> None:
        self.inputs = dict(inputs)
        self.output = output
        self.rule_base = rule_base
        self.t_norm = t_norm

    def _fuzzify_and_fire(self, values: Mapping[str, float]):
        memberships = {name: var.fuzzify(values[name]) for name, var in self.inputs.items()}
        firing = {r.rule_id: r.firing_strength(memberships, self.t_norm) for r in self.rule_base}
        return memberships, firing

    @abstractmethod
    def infer(self, values: Mapping[str, float]) -> InferenceResult:
        """Повний цикл виводу для чітких вхідних значень {змінна: значення}."""


class MamdaniEngine(FuzzyEngine):
    """Мамдані: фазифікація -> агрегування (t-норма) -> імплікація min -> акумуляція max
    -> дефазифікація методом центру ваги (CoG) на дискретній сітці виходу."""

    def __init__(self, inputs, output, rule_base, t_norm: str = "min", resolution: int = 1001) -> None:
        super().__init__(inputs, output, rule_base, t_norm)
        self.grid = output.universe(resolution)
        self._terms = output.membership_arrays(self.grid)  # ФН виходу обчислюються один раз

    def infer(self, values: Mapping[str, float]) -> InferenceResult:
        memberships, firing = self._fuzzify_and_fire(values)
        aggregated = np.zeros_like(self.grid)
        for rule in self.rule_base:
            w = firing[rule.rule_id]
            if w > EPS:
                np.maximum(aggregated, np.minimum(w, self._terms[rule.consequent]), out=aggregated)
        area = aggregated.sum()  # сітка рівномірна, тому крок інтегрування скорочується
        crisp = float((self.grid * aggregated).sum() / area) if area > 0 else self.output.min_val
        active = sum(1 for w in firing.values() if w > EPS)
        return InferenceResult(crisp, active, firing, memberships, aggregated=aggregated)


class SugenoEngine(FuzzyEngine):
    """Такагі-Сугено (TSK): y* = sum(w_i * y_i) / sum(w_i), y_i = a_i*x1 + b_i*x2 + c_i."""

    def infer(self, values: Mapping[str, float]) -> InferenceResult:
        memberships, firing = self._fuzzify_and_fire(values)
        crisp_in = {n: self.inputs[n].clamp(values[n]) for n in self.inputs}
        num = den = 0.0
        outputs: Dict[str, float] = {}
        for rule in self.rule_base:
            w = firing[rule.rule_id]
            if w > EPS:
                y_i = rule.sugeno_output(crisp_in)
                outputs[rule.rule_id] = y_i
                num += w * y_i
                den += w
        crisp = num / den if den > 0 else self.output.min_val
        crisp = min(max(crisp, self.output.min_val), self.output.max_val)  # діапазон виходу
        active = sum(1 for w in firing.values() if w > EPS)
        return InferenceResult(crisp, active, firing, memberships, rule_outputs=outputs)
