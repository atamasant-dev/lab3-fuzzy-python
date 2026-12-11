"""Лабораторна робота №3. Варіант 2 (CS): нечітка система оцінки ризику кібератаки.

Входи: ReqRate (0..1000 req/s), FailedAuth (0..50). Вихід: ThreatLevel (0..100 %).
Порівняння алгоритмів виводу: Mamdani vs Sugeno (TSK).

Запуск:  python main.py
         python main.py --req 520 --failed 18     (власний тест-кейс)
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from tabulate import tabulate

from src.config_loader import load_system
from src.plots import plot_cross_sections, plot_mamdani_inference, plot_surfaces, plot_terms

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

WATCH_THRESHOLD = 25.0   # від цього рівня — «моніторинг»
ALERT_THRESHOLD = 50.0   # від цього рівня — «ТРИВОГА / блокування»

SCENARIOS = [
    ("S1", "Нормальний трафік", 60, 1),
    ("S2", "Завантажений легітимний сервіс", 300, 4),
    ("S3", "Brute-force (середній трафік)", 120, 35),
    ("S4", "Повільний brute-force (low-and-slow)", 40, 28),
    ("S5", "DDoS-флуд без автентифікації", 900, 2),
    ("S6", "Комбінована атака", 850, 40),
]


def decision(level: float) -> str:
    if level >= ALERT_THRESHOLD:
        return "ТРИВОГА"
    return "моніторинг" if level >= WATCH_THRESHOLD else "норма"


def measure_engine(engine, values: Dict[str, float], repeats: int) -> Dict[str, float]:
    """Час виводу (perf_counter, медіана та p99 з `repeats` викликів) і піковий обсяг пам'яті (tracemalloc)."""
    engine.infer(values)  # прогрів (кеші, імпорти)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        engine.infer(values)
        times.append((time.perf_counter() - t0) * 1000.0)
    tracemalloc.start()
    result = engine.infer(values)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"crisp": result.crisp, "active": result.active_rules,
            "time_ms": float(np.median(times)), "time_p99_ms": float(np.percentile(times, 99)),
            "peak_kb": peak / 1024.0, "result": result}


def sweep_surface(system, n: int = 101):
    """Поверхня керування обох алгоритмів на сітці n x n + середній час виводу по всій поверхні."""
    r_grid = np.linspace(system.inputs["ReqRate"].min_val, system.inputs["ReqRate"].max_val, n)
    f_grid = np.linspace(system.inputs["FailedAuth"].min_val, system.inputs["FailedAuth"].max_val, n)
    out, timing = {}, {}
    for name, engine in (("Mamdani", system.mamdani), ("Sugeno", system.sugeno)):
        z = np.zeros((n, n))
        t0 = time.perf_counter()
        for i, f in enumerate(f_grid):
            for j, r in enumerate(r_grid):
                z[i, j] = engine.infer({"ReqRate": r, "FailedAuth": f}).crisp
        timing[name] = (time.perf_counter() - t0) / (n * n) * 1e6  # мкс на виклик
        out[name] = z
    return r_grid, f_grid, out, timing


def bilinear(z: np.ndarray, r_grid, f_grid, r: float, f: float) -> float:
    """Білінійна інтерполяція попередньо обчисленої поверхні (таблиця пошуку, LUT)."""
    j = min(int(np.searchsorted(r_grid, r, side="right")) - 1, len(r_grid) - 2)
    i = min(int(np.searchsorted(f_grid, f, side="right")) - 1, len(f_grid) - 2)
    tr = (r - r_grid[j]) / (r_grid[j + 1] - r_grid[j])
    tf = (f - f_grid[i]) / (f_grid[i + 1] - f_grid[i])
    return float((1 - tf) * ((1 - tr) * z[i, j] + tr * z[i, j + 1]) + tf * ((1 - tr) * z[i + 1, j] + tr * z[i + 1, j + 1]))


def lut_error(system, r_grid, f_grid, z, n_points: int = 1500) -> Dict[str, Dict[str, float]]:
    """Похибка LUT 101 x 101 з білінійною інтерполяцією відносно точного виводу (випадкові точки, seed = 7)."""
    rng = np.random.default_rng(7)
    pts = list(zip(rng.uniform(0, 1000, n_points), rng.uniform(0, 50, n_points)))
    out = {}
    for name, engine in (("Mamdani", system.mamdani), ("Sugeno", system.sugeno)):
        err = np.array([abs(bilinear(z[name], r_grid, f_grid, r, f) - engine.infer({"ReqRate": r, "FailedAuth": f}).crisp)
                        for r, f in pts])
        out[name] = {"mean_err": float(err.mean()), "max_err": float(err.max())}
    return out


def alert_flips(z: np.ndarray, threshold: float) -> Dict[str, int]:
    """Кроки сітки, де зростання входу змінює рішення з «тривога» на «не тривога» (небажана немонотонність)."""
    flips = int(((z[:, :-1] >= threshold) & (z[:, 1:] < threshold)).sum()
                + ((z[:-1, :] >= threshold) & (z[1:, :] < threshold)).sum())
    return {"flips": flips, "steps": int(z[:, :-1].size + z[:-1, :].size)}


def smoothness(z: np.ndarray) -> Dict[str, float]:
    """Метрики гладкості поверхні керування (вісі нормовано до [0, 1], крок h = 1/(n-1))."""
    n = z.shape[0]
    h = 1.0 / (n - 1)
    d_r, d_f = np.diff(z, axis=1) / h, np.diff(z, axis=0) / h
    d2_r, d2_f = np.diff(z, 2, axis=1) / h**2, np.diff(z, 2, axis=0) / h**2
    steps_r, steps_f = np.diff(z, axis=1), np.diff(z, axis=0)          # різниці між сусідніми вузлами сітки
    drops = np.concatenate([(steps_r < -1e-9).ravel(), (steps_f < -1e-9).ravel()])
    return {"min": float(z.min()), "max": float(z.max()),
            "max_gradient": float(max(np.abs(d_r).max(), np.abs(d_f).max())),
            "mean_abs_curvature": float((np.abs(d2_r).mean() + np.abs(d2_f).mean()) / 2.0),
            "drop_share_pct": float(drops.mean() * 100.0),             # частка кроків, де вихід ЗНИЖУЄТЬСЯ
            "max_drop": float(max(-steps_r.min(), -steps_f.min(), 0.0)),  # найбільше зниження за крок
            # найбільша кумулятивна «просадка» вздовж будь-якого перерізу: max(попередній максимум − значення)
            "max_dip": float(max((np.maximum.accumulate(z, axis=1) - z).max(),
                                 (np.maximum.accumulate(z, axis=0) - z).max()))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Лаб. №3, варіант 2: Mamdani vs Sugeno")
    parser.add_argument("--req", type=float, default=520.0, help="ReqRate, req/s (0..1000)")
    parser.add_argument("--failed", type=float, default=18.0, help="FailedAuth (0..50)")
    parser.add_argument("--repeats", type=int, default=2000, help="кількість повторів для вимірювання часу")
    parser.add_argument("--no-plots", action="store_true", help="не будувати графіки")
    args = parser.parse_args()

    print("=" * 90)
    print("  ЛАБОРАТОРНА РОБОТА №3: НЕЧІТКА ЛОГІКА ТА НЕЧІТКИЙ ВИВІД (PYTHON 3.10+)")
    print("  ВАРІАНТ 2: Нечітка система оцінки ризику кібератаки у мережевому трафіку")
    print("=" * 90 + "\n")

    system = load_system()
    case = {"ReqRate": args.req, "FailedAuth": args.failed}

    # ---- 1. Аналіз бази правил ------------------------------------------------
    rb = system.rule_base
    missing = rb.missing_combinations(system.inputs)
    conflicts = rb.conflicts()
    mono = rb.monotonicity_violations(system.inputs, list(system.output.terms))
    n_combo = int(np.prod([len(v.terms) for v in system.inputs.values()]))
    print(f"[БАЗА ПРАВИЛ] Правил: {len(rb)} з {n_combo} можливих комбінацій термів")
    print(f"  Повнота:            {'так' if not missing else 'НІ, відсутні: ' + str(missing)}")
    print(f"  Несуперечливість:   {'так' if not conflicts else 'НІ: ' + str(conflicts)}")
    print(f"  Монотонність:       {'так' if not mono else 'НІ: ' + '; '.join(mono)}\n")

    # ---- 2. Основний тест-кейс -------------------------------------------------
    print(f"[ТЕСТ-КЕЙС] ReqRate = {args.req:g} req/s, FailedAuth = {args.failed:g}\n")
    mem = {n: v.fuzzify(case[n]) for n, v in system.inputs.items()}
    for n, d in mem.items():
        print(f"  Фазифікація {n}: " + ", ".join(f"{t} = {m:.3f}" for t, m in d.items()))
    print()

    m = measure_engine(system.mamdani, case, args.repeats)
    s = measure_engine(system.sugeno, case, args.repeats)
    table = pd.DataFrame([
        {"Алгоритм": "Mamdani Inference", "Crisp ThreatLevel (%)": f"{m['crisp']:.2f}",
         "Active Rules": m["active"], "Execution Time (ms)": f"{m['time_ms']:.4f}",
         "Peak Memory (KB)": f"{m['peak_kb']:.1f}"},
        {"Алгоритм": "Takagi-Sugeno (TSK)", "Crisp ThreatLevel (%)": f"{s['crisp']:.2f}",
         "Active Rules": s["active"], "Execution Time (ms)": f"{s['time_ms']:.4f}",
         "Peak Memory (KB)": f"{s['peak_kb']:.1f}"},
    ])
    print(tabulate(table, headers="keys", tablefmt="github", showindex=False))
    print(f"\n  Час: медіана з {args.repeats} викликів; p99: Mamdani {m['time_p99_ms']:.4f} мс, "
          f"Sugeno {s['time_p99_ms']:.4f} мс")
    print("  Активні правила: " + "; ".join(
        f"{rid} (w = {w:.3f})" for rid, w in m["result"].firing.items() if w > 0))
    print("  Висновки правил Сугено y_i: " + "; ".join(
        f"{rid} = {y:.1f}" for rid, y in s["result"].rule_outputs.items()))
    print(f"  Рішення: {decision(m['crisp'])} (Mamdani), {decision(s['crisp'])} (Sugeno)\n")

    # ---- 3. Сценарії ------------------------------------------------------------
    rows, scen = [], []
    rule_meaning = {r.rule_id: r.meaning for r in rb}
    for sid, title, r_val, f_val in SCENARIOS:
        v = {"ReqRate": r_val, "FailedAuth": f_val}
        a, b = system.mamdani.infer(v), system.sugeno.infer(v)
        dominant = max(a.firing, key=a.firing.get)
        rows.append({"№": sid, "Сценарій": title, "ReqRate": r_val, "FailedAuth": f_val,
                     "Mamdani (%)": f"{a.crisp:.1f}", "Sugeno (%)": f"{b.crisp:.1f}",
                     "Рішення": decision(a.crisp), "Домінує правило": f"{dominant}"})
        scen.append({"id": sid, "title": title, "req": r_val, "failed": f_val, "mamdani": a.crisp,
                     "sugeno": b.crisp, "active": a.active_rules, "decision_mamdani": decision(a.crisp),
                     "decision_sugeno": decision(b.crisp), "dominant_rule": dominant,
                     "dominant_meaning": rule_meaning[dominant]})
    print("[СЦЕНАРІЇ] Типові ситуації мережевого трафіку")
    print(tabulate(pd.DataFrame(rows), headers="keys", tablefmt="github", showindex=False))
    print(f"\n  Пороги рішення: ThreatLevel >= {ALERT_THRESHOLD:g}% — ТРИВОГА, >= {WATCH_THRESHOLD:g}% — моніторинг\n")

    # ---- 4. Гладкість та узгодженість ------------------------------------------
    r_grid, f_grid, z, grid_time = sweep_surface(system)
    sm = {k: {**smoothness(v), **{"alert_" + a: b for a, b in alert_flips(v, ALERT_THRESHOLD).items()}}
          for k, v in z.items()}
    diff = z["Sugeno"] - z["Mamdani"]
    imax = np.unravel_index(np.abs(diff).argmax(), diff.shape)
    agree = {"mean_abs": float(np.abs(diff).mean()), "max_abs": float(np.abs(diff).max()),
             "max_at_req": float(r_grid[imax[1]]), "max_at_failed": float(f_grid[imax[0]]),
             "decision_agreement_pct": float(((z["Mamdani"] >= ALERT_THRESHOLD)
                                              == (z["Sugeno"] >= ALERT_THRESHOLD)).mean() * 100)}
    print("[ПОВЕРХНЯ КЕРУВАННЯ] сітка 101 x 101")
    sm_tbl = pd.DataFrame([{"Алгоритм": k, "min (%)": f"{v['min']:.1f}", "max (%)": f"{v['max']:.1f}",
                            "Макс. градієнт": f"{v['max_gradient']:.0f}",
                            "Серед. |кривина|": f"{v['mean_abs_curvature']:.0f}",
                            "Кроки зі спадом (%)": f"{v['drop_share_pct']:.1f}",
                            "Макс. спад за крок (п.п.)": f"{v['max_drop']:.2f}",
                            "Макс. просадка (п.п.)": f"{v['max_dip']:.2f}",
                            "Серед. час виклику (мкс)": f"{grid_time[k]:.1f}"} for k, v in sm.items()])
    print(tabulate(sm_tbl, headers="keys", tablefmt="github", showindex=False))
    print(f"\n  Узгодженість: середня |Δ| = {agree['mean_abs']:.2f} п.п., максимальна |Δ| = {agree['max_abs']:.2f} п.п. "
          f"(ReqRate = {agree['max_at_req']:.0f}, FailedAuth = {agree['max_at_failed']:.1f}); "
          f"однакове рішення «тривога/не тривога» у {agree['decision_agreement_pct']:.1f}% точок\n")

    lut = lut_error(system, r_grid, f_grid, z)
    print("[LUT] білінійна інтерполяція таблиці 101 x 101 проти точного виводу (1500 випадкових точок): "
          + "; ".join(f"{k}: середня {v['mean_err']:.3f}, макс. {v['max_err']:.3f} п.п." for k, v in lut.items()) + "\n")

    # Плато терма High за ReqRate: чи реагує вихід на подальше зростання навантаження
    plateau = {name: [eng.infer({"ReqRate": r_val, "FailedAuth": 2}).crisp for r_val in (600, 1000)]
               for name, eng in (("Mamdani", system.mamdani), ("Sugeno", system.sugeno))}

    # ---- 5. Збереження результатів і графіки -----------------------------------
    REPORTS.mkdir(parents=True, exist_ok=True)
    cfg = system.config
    results = {
        "meta": {"python": sys.version.split()[0], "platform": platform.platform(), "repeats": args.repeats,
                 "alert_threshold": ALERT_THRESHOLD, "watch_threshold": WATCH_THRESHOLD},
        "case": {"req": args.req, "failed": args.failed,
                 "memberships": {n: {t: float(x) for t, x in d.items()} for n, d in mem.items()},
                 "firing": {k: float(v) for k, v in m["result"].firing.items()},
                 "rule_outputs": {k: float(v) for k, v in s["result"].rule_outputs.items()}},
        "engines": {"Mamdani": {k: float(v) for k, v in m.items() if k != "result"},
                    "Sugeno": {k: float(v) for k, v in s.items() if k != "result"}},
        "rule_base": {"n_rules": len(rb), "n_combinations": n_combo, "missing": [list(x) for x in missing],
                      "conflicts": [list(x) for x in conflicts], "monotonicity_violations": mono},
        "rules": [{"id": r.rule_id, "if": dict(r.antecedent), "then": r.consequent,
                   "sugeno": dict(r.sugeno), "meaning": r.meaning} for r in rb],
        "terms": {**{n: {"range": [v.min_val, v.max_val], "unit": v.unit,
                         "terms": {t: {"type": type(f.mf).__name__, "params": list(f.mf.params)}
                                   for t, f in v.terms.items()}} for n, v in system.inputs.items()},
                  system.output.name: {"range": [system.output.min_val, system.output.max_val],
                                       "unit": system.output.unit,
                                       "terms": {t: {"type": type(f.mf).__name__, "params": list(f.mf.params)}
                                                 for t, f in system.output.terms.items()}}},
        "t_norm": cfg["system"]["t_norm"], "resolution": cfg["system"]["mamdani"]["resolution"],
        "scenarios": scen, "plateau": plateau, "lut": lut, "smoothness": sm, "grid_time_us": grid_time, "agreement": agree,
    }
    (REPORTS / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_plots:
        crisp = {"Mamdani": m["crisp"], "Sugeno": s["crisp"]}
        plot_terms(system, case, crisp, FIGURES / "01_terms.png")
        plot_mamdani_inference(system, m["result"], crisp, FIGURES / "02_mamdani_inference.png")
        plot_surfaces(r_grid, f_grid, z["Mamdani"], z["Sugeno"], FIGURES / "03_surfaces.png")
        r_dense = np.linspace(0, 1000, 201)
        f_dense = np.linspace(0, 50, 201)
        plot_cross_sections(
            r_dense, f_dense,
            lambda r, f: system.mamdani.infer({"ReqRate": r, "FailedAuth": f}).crisp,
            lambda r, f: system.sugeno.infer({"ReqRate": r, "FailedAuth": f}).crisp,
            FIGURES / "04_cross_sections.png")
        print("[ЗБЕРЕЖЕНО] reports/results.json та 4 графіки у reports/figures/")
    print("\n[УСПІШНО] Моделювання нечіткого контролера завершено.")


if __name__ == "__main__":
    main()
