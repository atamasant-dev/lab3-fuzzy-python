"""Графіки для звіту: терми, ілюстрація виводу Мамдані, поверхні керування, перерізи."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # без GUI: працює в терміналі та на сервері
import matplotlib.pyplot as plt
import numpy as np

from src.config_loader import FuzzySystem
from src.fuzzy_set import LinguisticVariable

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
TERM_COLORS = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]
MAMDANI_COLOR, SUGENO_COLOR = "#d62728", "#1f77b4"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_terms(ax, var: LinguisticVariable, title: str) -> None:
    u = var.universe(1001)
    for color, (name, arr) in zip(TERM_COLORS, var.membership_arrays(u).items()):
        ax.plot(u, arr, lw=2, color=color, label=name)
        ax.fill_between(u, arr, alpha=0.08, color=color)
    unit = f", {var.unit}" if var.unit else ""
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(f"{var.name}{unit}")
    ax.set_ylabel("μ(x)")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(var.terms) + 2, frameon=False)


def plot_terms(system: FuzzySystem, case: Dict[str, float], crisp: Dict[str, float], path: Path) -> None:
    """Рис. 1: функції належності входів і виходу; штрих — вхідний тест-кейс та чіткі виходи."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (name, var) in zip(axes[:2], system.inputs.items()):
        _plot_terms(ax, var, f"Вхід: {var.name}")
        ax.axvline(case[name], color="k", ls="--", lw=1)
    _plot_terms(axes[2], system.output, "Вихід: ThreatLevel")
    axes[2].axvline(crisp["Mamdani"], color=MAMDANI_COLOR, ls="--", lw=1.4, label="Мамдані")
    axes[2].axvline(crisp["Sugeno"], color=SUGENO_COLOR, ls=":", lw=1.8, label="Сугено")
    axes[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    _save(fig, path)


def plot_mamdani_inference(system: FuzzySystem, result, crisp: Dict[str, float], path: Path) -> None:
    """Рис. 2: акумульована нечітка множина виходу та центр ваги для тест-кейсу."""
    eng = system.mamdani
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for color, (name, arr) in zip(TERM_COLORS, eng._terms.items()):
        ax.plot(eng.grid, arr, color=color, lw=1, alpha=0.6, label=f"терм {name}")
    ax.fill_between(eng.grid, result.aggregated, color="#9467bd", alpha=0.45, label="акумульована множина (max)")
    ax.axvline(crisp["Mamdani"], color=MAMDANI_COLOR, lw=2, label=f"Мамдані (CoG) = {crisp['Mamdani']:.2f}%")
    ax.axvline(crisp["Sugeno"], color=SUGENO_COLOR, lw=2, ls="--", label=f"Сугено = {crisp['Sugeno']:.2f}%")
    ax.set_xlabel("ThreatLevel, %")
    ax.set_ylabel("μ(y)")
    ax.set_ylim(-0.02, 1.08)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Вивід Мамдані для тест-кейсу: зрізані терми, акумуляція та центр ваги", fontsize=10)
    _save(fig, path)


def plot_surfaces(r_grid, f_grid, z_mamdani, z_sugeno, path: Path) -> None:
    """Рис. 3: поверхні керування обох алгоритмів та їх різниця."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    extent = [r_grid[0], r_grid[-1], f_grid[0], f_grid[-1]]
    for ax, z, title in zip(axes[:2], (z_mamdani, z_sugeno), ("Мамдані (центр ваги)", "Такагі-Сугено (TSK-1)")):
        im = ax.imshow(z, origin="lower", extent=extent, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=100)
        cs = ax.contour(r_grid, f_grid, z, levels=[25, 50, 75], colors="k", linewidths=0.7)
        ax.clabel(cs, fmt="%d", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("ReqRate, req/s")
        ax.set_ylabel("FailedAuth")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="ThreatLevel, %")
    diff = z_sugeno - z_mamdani
    lim = float(np.abs(diff).max())
    im = axes[2].imshow(diff, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[2].set_title("Різниця: Сугено − Мамдані", fontsize=10)
    axes[2].set_xlabel("ReqRate, req/s")
    axes[2].set_ylabel("FailedAuth")
    axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], label="Δ, п.п.")
    _save(fig, path)


def plot_cross_sections(r_grid, f_grid, mam, sug, path: Path) -> None:
    """Рис. 4: перерізи поверхні (гладкість керування). mam/sug — функції (R, F) -> ThreatLevel."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for f_fixed, color in zip((2, 15, 40), TERM_COLORS[:3]):
        axes[0].plot(r_grid, [mam(r, f_fixed) for r in r_grid], color=color, lw=2, label=f"Мамдані, F={f_fixed}")
        axes[0].plot(r_grid, [sug(r, f_fixed) for r in r_grid], color=color, lw=1.5, ls="--", label=f"Сугено, F={f_fixed}")
    axes[0].set_xlabel("ReqRate, req/s")
    axes[0].set_ylabel("ThreatLevel, %")
    axes[0].set_title("Переріз за ReqRate (FailedAuth = const)", fontsize=10)
    axes[0].legend(fontsize=7, ncol=2)
    for r_fixed, color in zip((50, 300, 800), TERM_COLORS[:3]):
        axes[1].plot(f_grid, [mam(r_fixed, f) for f in f_grid], color=color, lw=2, label=f"Мамдані, R={r_fixed}")
        axes[1].plot(f_grid, [sug(r_fixed, f) for f in f_grid], color=color, lw=1.5, ls="--", label=f"Сугено, R={r_fixed}")
    axes[1].set_xlabel("FailedAuth")
    axes[1].set_ylabel("ThreatLevel, %")
    axes[1].set_title("Переріз за FailedAuth (ReqRate = const)", fontsize=10)
    axes[1].legend(fontsize=7, ncol=2)
    _save(fig, path)
