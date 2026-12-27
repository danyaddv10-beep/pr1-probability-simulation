"""Практична робота № 1-2: Моделювання випадкових подій засобами програмування.

Блок 1: Прості події (випробування Бернуллі) та перевірка Закону великих чисел (ЗВЧ).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPHICS_DIR = BASE_DIR / "graphics"

BLOCK1_N_VALUES = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
DEFAULT_P = 0.35
DEFAULT_SEED = 42


@dataclass
class BernoulliResult:
    n: int
    successes: int
    frequency: float
    abs_error: float


def simulate_bernoulli_trials(
    p: float = DEFAULT_P,
    n_values: list[int] | None = None,
    seed: int = DEFAULT_SEED,
) -> list[BernoulliResult]:
    """Виконує серії випробувань Бернуллі для заданих значень N.

    Подія A відбувається, якщо випадкове число r ∈ [0, 1) задовольняє r < p.
    """
    if n_values is None:
        n_values = BLOCK1_N_VALUES

    rng = random.Random(seed)
    results: list[BernoulliResult] = []

    for n in n_values:
        successes = sum(1 for _ in range(n) if rng.random() < p)
        frequency = successes / n
        abs_error = abs(frequency - p)
        results.append(
            BernoulliResult(
                n=n,
                successes=successes,
                frequency=frequency,
                abs_error=abs_error,
            )
        )

    return results


def print_block1_table(results: list[BernoulliResult], p: float = DEFAULT_P) -> None:
    """Виводить таблицю результатів Блоку 1 у консоль."""
    print(f"=== Блок 1. Перевірка Закону великих чисел (P(A) = {p}, seed = {DEFAULT_SEED}) ===")
    print(f"{'N':>10} | {'M (успіхи)':>12} | {'W(A) = M/N':>12} | {'Δ = |W(A)-P(A)|':>16}")
    print("-" * 60)
    for row in results:
        print(
            f"{row.n:>10} | {row.successes:>12} | {row.frequency:>12.6f} | {row.abs_error:>16.6f}"
        )


def plot_block1(
    results: list[BernoulliResult],
    p: float = DEFAULT_P,
    output_path: Path | None = None,
) -> Path | None:
    """Будує графік залежності відносної частоти W(A) від N (логарифмічна шкала X)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Увага] matplotlib не встановлено — побудову графіка пропущено.")
        return None

    if output_path is None:
        output_path = GRAPHICS_DIR / "simulation_results.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ns = [r.n for r in results]
    freqs = [r.frequency for r in results]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ax.plot(ns, freqs, marker="o", linewidth=2, color="#1f77b4", label="Відносна частота W(A) = M/N")
    ax.axhline(p, color="#d62728", linestyle="--", linewidth=1.8, label=f"Теоретична ймовірність P(A) = {p}")
    ax.set_xscale("log")
    ax.set_xlabel("Кількість випробувань N (логарифмічна шкала)")
    ax.set_ylabel("Ймовірність / Частота")
    ax.set_title("Блок 1. Збіжність відносної частоти W(A) до P(A) (ЗВЧ)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> None:
    block1_results = simulate_bernoulli_trials(p=DEFAULT_P, seed=DEFAULT_SEED)
    print_block1_table(block1_results, p=DEFAULT_P)
    saved = plot_block1(block1_results, p=DEFAULT_P)
    if saved is not None:
        print(f"\nГрафік збережено у: {saved}")


if __name__ == "__main__":
    main()
