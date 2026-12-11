"""Завантаження системи з config/rules_config.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import yaml

from src.fuzzy_engine import MamdaniEngine, SugenoEngine
from src.fuzzy_mf import create_mf
from src.fuzzy_rules import Rule, RuleBase
from src.fuzzy_set import LinguisticVariable

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "rules_config.yaml"


@dataclass
class FuzzySystem:
    """Готова система: змінні, база правил та обидва двигуни виводу."""

    inputs: Dict[str, LinguisticVariable]
    output: LinguisticVariable
    rule_base: RuleBase
    mamdani: MamdaniEngine
    sugeno: SugenoEngine
    config: dict


def _build_variable(name: str, spec: dict) -> LinguisticVariable:
    lo, hi = spec["range"]
    var = LinguisticVariable(name, lo, hi, spec.get("unit", ""))
    for term_name, term in spec["terms"].items():
        var.add_term(term_name, create_mf(term["type"], term["params"]))
    return var


def load_system(path: Path = DEFAULT_CONFIG) -> FuzzySystem:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    inputs = {name: _build_variable(name, spec) for name, spec in cfg["inputs"].items()}
    (out_name, out_spec), = cfg["output"].items()
    output = _build_variable(out_name, out_spec)

    rules = []
    for item in cfg["rules"]:
        if item["then"] not in output.terms:
            raise ValueError(f"{item['id']}: невідомий терм виходу {item['then']!r}")
        for var, term in item["if"].items():
            if term not in inputs[var].terms:
                raise ValueError(f"{item['id']}: у змінній {var} немає терма {term!r}")
        rules.append(Rule(item["id"], item["if"], item["then"], item.get("sugeno", {}),
                          item.get("meaning", "")))
    rule_base = RuleBase(rules)

    t_norm = cfg["system"].get("t_norm", "min")
    resolution = cfg["system"]["mamdani"].get("resolution", 1001)
    mamdani = MamdaniEngine(inputs, output, rule_base, t_norm, resolution)
    sugeno = SugenoEngine(inputs, output, rule_base, t_norm)
    return FuzzySystem(inputs, output, rule_base, mamdani, sugeno, cfg)
