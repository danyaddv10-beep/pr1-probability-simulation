"""Практична робота № 1-2: Блок 2 — Класична та геометрична ймовірність за варіантом.

Номер студента у списку: N_student = 3
Формула вибору варіанта: Variant = (3 mod 6) + 1 = 4.

Варіант 4. Геометрична ймовірність: задача про зустріч.
Дві події (запити) x, y приходять незалежно та рівномірно у вікні часу [0, T], T = 60.
Подія A («зустріч» / конфлікт) відбувається, якщо |x - y| <= tau, де tau = 10.
Протилежна подія A_bar («відсутність зустрічі»): |x - y| > tau.

Точне теоретичне значення (відношення площ у квадраті T x T):
    P(A)     = 1 - ((T - tau) / T)^2 = 1 - (50/60)^2 = 11/36 ≈ 0.305556
    P(A_bar) = 1 - P(A)              = (50/60)^2     = 25/36 ≈ 0.694444
"""

from __future__ import annotations

import random
from dataclasses import dataclass

T_WINDOW = 60.0
TAU = 10.0
DEFAULT_SEED = 42
N_SERIES = [100, 1_000, 10_000, 100_000, 1_000_000]


@dataclass
class MeetingResult:
    n: int
    meetings: int
    no_meetings: int
    p_meet_est: float
    p_no_meet_est: float
    err_meet: float
    err_no_meet: float
    complement_check: float


def theoretical_meeting_probability(t_window: float = T_WINDOW, tau: float = TAU) -> float:
    """Обчислює точну геометричну ймовірність зустрічі P(|x - y| <= tau) на [0, T]^2."""
    return 1.0 - ((t_window - tau) / t_window) ** 2


def simulate_meeting_problem(
    n_values: list[int] | None = None,
    t_window: float = T_WINDOW,
    tau: float = TAU,
    seed: int = DEFAULT_SEED,
) -> list[MeetingResult]:
    """Моделює задачу про зустріч для серії обсягів вибірки N."""
    if n_values is None:
        n_values = N_SERIES

    p_meet_true = theoretical_meeting_probability(t_window, tau)
    p_no_meet_true = 1.0 - p_meet_true

    rng = random.Random(seed)
    results: list[MeetingResult] = []

    for n in n_values:
        meetings = 0
        for _ in range(n):
            x = rng.uniform(0.0, t_window)
            y = rng.uniform(0.0, t_window)
            if abs(x - y) <= tau:
                meetings += 1

        no_meetings = n - meetings
        p_meet_est = meetings / n
        p_no_meet_est = no_meetings / n
        err_meet = abs(p_meet_est - p_meet_true)
        err_no_meet = abs(p_no_meet_est - p_no_meet_true)
        complement_check = abs(p_no_meet_est - (1.0 - p_meet_est))

        results.append(
            MeetingResult(
                n=n,
                meetings=meetings,
                no_meetings=no_meetings,
                p_meet_est=p_meet_est,
                p_no_meet_est=p_no_meet_est,
                err_meet=err_meet,
                err_no_meet=err_no_meet,
                complement_check=complement_check,
            )
        )

    return results


def sample_meeting_points(
    count: int = 2_000,
    t_window: float = T_WINDOW,
    tau: float = TAU,
    seed: int = DEFAULT_SEED,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Повертає вибірку точок (x, y) для візуалізації області зустрічі у квадраті T x T."""
    rng = random.Random(seed)
    inside: list[tuple[float, float]] = []
    outside: list[tuple[float, float]] = []
    for _ in range(count):
        x = rng.uniform(0.0, t_window)
        y = rng.uniform(0.0, t_window)
        if abs(x - y) <= tau:
            inside.append((x, y))
        else:
            outside.append((x, y))
    return inside, outside


def print_block2_table(results: list[MeetingResult]) -> None:
    """Виводить таблицю результатів Блоку 2 (Варіант 4) у консоль."""
    p_true = theoretical_meeting_probability()
    p_bar_true = 1.0 - p_true

    print("=== Блок 2. Варіант 4: Задача про зустріч (T = 60, tau = 10, seed = 42) ===")
    print(f"Теоретичне P(A)     = 11/36 ≈ {p_true:.6f}")
    print(f"Теоретичне P(A_bar) = 25/36 ≈ {p_bar_true:.6f}\n")
    print(
        f"{'N':>10} | {'Зустрічі':>10} | {'W(A)':>10} | {'Δ(A)':>10} | "
        f"{'W(A_bar)':>10} | {'Δ(A_bar)':>10} | {'W(A)+W(A_bar)':>13}"
    )
    print("-" * 88)
    for row in results:
        total = row.p_meet_est + row.p_no_meet_est
        print(
            f"{row.n:>10} | {row.meetings:>10} | {row.p_meet_est:>10.6f} | {row.err_meet:>10.6f} | "
            f"{row.p_no_meet_est:>10.6f} | {row.err_no_meet:>10.6f} | {total:>13.6f}"
        )


def main() -> None:
    results = simulate_meeting_problem()
    print_block2_table(results)


if __name__ == "__main__":
    main()
