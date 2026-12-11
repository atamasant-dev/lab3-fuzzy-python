"""Правила IF-THEN та база правил (RuleBase) із перевіркою повноти й несуперечливості."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from itertools import product
from typing import Callable, Dict, Iterable, List, Mapping, Tuple

from src.fuzzy_set import LinguisticVariable

# t-норми для агрегування умов правила (ЯКЩО A І B)
T_NORMS: Dict[str, Callable[[float, float], float]] = {
    "min": min,
    "prod": lambda a, b: a * b,
}


@dataclass(frozen=True)
class Rule:
    """ЯКЩО Input1 є A І Input2 є B ТОДІ Output є C (Мамдані) / y = f(x1, x2) (Сугено)."""

    rule_id: str
    antecedent: Mapping[str, str]            # вхідна змінна -> терм
    consequent: str                          # терм виходу (Мамдані)
    sugeno: Mapping[str, float] = field(default_factory=dict)  # коефіцієнти TSK + "const"
    meaning: str = ""

    def firing_strength(self, memberships: Mapping[str, Mapping[str, float]],
                        t_norm: str = "min") -> float:
        """Ступінь істинності умови правила w_i (агрегування t-нормою)."""
        degrees = [memberships[var][term] for var, term in self.antecedent.items()]
        return reduce(T_NORMS[t_norm], degrees)

    def sugeno_output(self, values: Mapping[str, float]) -> float:
        """Лінійна функція висновку TSK: y_i = const + sum(coef_v * x_v)."""
        return self.sugeno.get("const", 0.0) + sum(
            coef * values[var] for var, coef in self.sugeno.items() if var != "const")

    def __str__(self) -> str:
        cond = " AND ".join(f"{v} is {t}" for v, t in self.antecedent.items())
        return f"{self.rule_id}: IF {cond} THEN ThreatLevel is {self.consequent}"


class RuleBase:
    """База нечітких правил."""

    def __init__(self, rules: Iterable[Rule]) -> None:
        self.rules: List[Rule] = list(rules)

    def __len__(self) -> int:
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    # ------------------------------------------------------------------ #
    # Аналіз бази правил
    # ------------------------------------------------------------------ #
    def missing_combinations(self, inputs: Mapping[str, LinguisticVariable]) -> List[Tuple[str, ...]]:
        """Повнота: комбінації термів входів, для яких немає жодного правила."""
        names = list(inputs)
        covered = {tuple(r.antecedent[n] for n in names) for r in self.rules}
        all_combos = product(*(list(inputs[n].terms) for n in names))
        return [c for c in all_combos if c not in covered]

    def conflicts(self) -> List[Tuple[str, str]]:
        """Несуперечливість: пари правил з однаковою умовою, але різними висновками."""
        seen: Dict[Tuple, Rule] = {}
        bad: List[Tuple[str, str]] = []
        for r in self.rules:
            key = tuple(sorted(r.antecedent.items()))
            if key in seen and seen[key].consequent != r.consequent:
                bad.append((seen[key].rule_id, r.rule_id))
            seen.setdefault(key, r)
        return bad

    def monotonicity_violations(self, inputs: Mapping[str, LinguisticVariable],
                                output_order: List[str]) -> List[str]:
        """Монотонність: збільшення терма будь-якого входу не повинно знижувати рівень загрози.

        Порядок термів входів береться з порядку їх оголошення (Low < Medium < High ...).
        """
        rank = {t: i for i, t in enumerate(output_order)}
        names = list(inputs)
        index = {tuple(r.antecedent[n] for n in names): r for r in self.rules}
        problems: List[str] = []
        for combo, rule in index.items():
            for pos, name in enumerate(names):
                terms = list(inputs[name].terms)
                nxt_i = terms.index(combo[pos]) + 1
                if nxt_i >= len(terms):
                    continue
                neighbour = combo[:pos] + (terms[nxt_i],) + combo[pos + 1:]
                other = index.get(neighbour)
                if other and rank[other.consequent] < rank[rule.consequent]:
                    problems.append(f"{rule.rule_id} -> {other.rule_id} ({name}: "
                                    f"{combo[pos]} -> {terms[nxt_i]}) знижує рівень загрози")
        return problems
