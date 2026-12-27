"""Практична робота № 1-2: Моделювання випадкових подій засобами програмування.

Містить:
- Блок 1: Прості події (випробування Бернуллі) та перевірка Закону великих чисел (ЗВЧ).
- Блок 2: Виклик симуляції за варіантом (Варіант 4 — задача про зустріч, block2_variants.py).
- Блок 3: Геометрична ймовірність методом Монте-Карло — оцінка числа π.
- Блок 4: Професійна комплексна задача (Варіант 3 — аналіз класів відповідей API).
- Побудова та збереження зведених графіків у graphics/simulation_results.png.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

from block2_variants import (
    TAU,
    T_WINDOW,
    print_block2_table,
    sample_meeting_points,
    simulate_meeting_problem,
    theoretical_meeting_probability,
)

BASE_DIR = Path(__file__).resolve().parent.parent
GRAPHICS_DIR = BASE_DIR / "graphics"

BLOCK1_N_VALUES = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
BLOCK3_N_VALUES = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]
DEFAULT_P = 0.35
DEFAULT_SEED = 42


@dataclass
class BernoulliResult:
    n: int
    successes: int
    frequency: float
    abs_error: float


@dataclass
class PiResult:
    n: int
    inside_circle: int
    pi_estimate: float
    abs_error: float


@dataclass
class ApiClassResult:
    code_class: str
    count: int
    probability: float
    percent: float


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


def simulate_pi_monte_carlo(
    n_values: list[int] | None = None,
    seed: int = DEFAULT_SEED,
) -> list[PiResult]:
    """Оцінює число π методом Монте-Карло у квадраті [-1, 1] x [-1, 1].

    Точка (x, y) потрапляє в одиничне коло, якщо x^2 + y^2 <= 1.
    Оцінка: pi ≈ 4 * M / N.
    """
    if n_values is None:
        n_values = BLOCK3_N_VALUES

    rng = random.Random(seed)
    results: list[PiResult] = []

    for n in n_values:
        inside = 0
        for _ in range(n):
            x = rng.uniform(-1.0, 1.0)
            y = rng.uniform(-1.0, 1.0)
            if x * x + y * y <= 1.0:
                inside += 1
        pi_est = 4.0 * inside / n
        abs_error = abs(pi_est - math.pi)
        results.append(
            PiResult(
                n=n,
                inside_circle=inside,
                pi_estimate=pi_est,
                abs_error=abs_error,
            )
        )

    return results


def analyze_block4_api(
    counts: dict[str, int] | None = None,
    sim_n: int = 100_000,
    seed: int = DEFAULT_SEED,
) -> tuple[list[ApiClassResult], dict[str, float]]:
    """Блок 4 (Варіант 3 — API): розрахунок статистичних ймовірностей та перевірка симуляцією.

    Із 10 000 API-запитів: 9700 — 2xx, 200 — 4xx, 100 — 5xx.
    """
    if counts is None:
        counts = {"2xx": 9_700, "4xx": 200, "5xx": 100}

    total = sum(counts.values())
    stats: list[ApiClassResult] = []
    for code_class, count in counts.items():
        prob = count / total
        stats.append(
            ApiClassResult(
                code_class=code_class,
                count=count,
                probability=prob,
                percent=prob * 100.0,
            )
        )

    # Перевірочна симуляція Монте-Карло з емпіричними ймовірностями
    rng = random.Random(seed)
    p_2xx = counts["2xx"] / total
    p_2xx_4xx = (counts["2xx"] + counts["4xx"]) / total
    sim_counts = {"2xx": 0, "4xx": 0, "5xx": 0}
    for _ in range(sim_n):
        r = rng.random()
        if r < p_2xx:
            sim_counts["2xx"] += 1
        elif r < p_2xx_4xx:
            sim_counts["4xx"] += 1
        else:
            sim_counts["5xx"] += 1

    sim_probs = {k: v / sim_n for k, v in sim_counts.items()}
    return stats, sim_probs


def print_block1_table(results: list[BernoulliResult], p: float = DEFAULT_P) -> None:
    print(f"=== Блок 1. Перевірка Закону великих чисел (P(A) = {p}, seed = {DEFAULT_SEED}) ===")
    print(f"{'N':>10} | {'M (успіхи)':>12} | {'W(A) = M/N':>12} | {'Δ = |W(A)-P(A)|':>16}")
    print("-" * 60)
    for row in results:
        print(
            f"{row.n:>10} | {row.successes:>12} | {row.frequency:>12.6f} | {row.abs_error:>16.6f}"
        )


def print_block3_table(results: list[PiResult]) -> None:
    print(f"\n=== Блок 3. Оцінка числа π методом Монте-Карло (math.pi = {math.pi:.6f}, seed = {DEFAULT_SEED}) ===")
    print(f"{'N':>10} | {'M (у колі)':>12} | {'π ≈ 4M/N':>12} | {'Δ = |π_est - π|':>16}")
    print("-" * 60)
    for row in results:
        print(
            f"{row.n:>10} | {row.inside_circle:>12} | {row.pi_estimate:>12.6f} | {row.abs_error:>16.6f}"
        )


def print_block4_table(stats: list[ApiClassResult], sim_probs: dict[str, float]) -> None:
    print("\n=== Блок 4. Варіант 3: API (із 10 000 запитів) ===")
    print(f"{'Клас':>6} | {'Кількість':>10} | {'W(клас)':>10} | {'Частка, %':>10} | {'Симуляція (N=100k)':>18}")
    print("-" * 68)
    total_prob = 0.0
    for row in stats:
        total_prob += row.probability
        print(
            f"{row.code_class:>6} | {row.count:>10} | {row.probability:>10.4f} | "
            f"{row.percent:>9.2f}% | {sim_probs[row.code_class]:>18.6f}"
        )
    print(f"Сума ймовірностей (перевірка повної групи): {total_prob:.4f}")


def plot_all_results(
    block1_results: list[BernoulliResult],
    block3_results: list[PiResult],
    block4_stats: list[ApiClassResult],
    p: float = DEFAULT_P,
    output_path: Path | None = None,
) -> Path | None:
    """Будує зведену фігуру з 4 графіками для Блоків 1–4 та зберігає у PNG."""
    if output_path is None:
        output_path = GRAPHICS_DIR / "simulation_results.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return _plot_fallback_with_pymupdf(
            block1_results=block1_results,
            block3_results=block3_results,
            block4_stats=block4_stats,
            p=p,
            output_path=output_path,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=160)
    fig.suptitle(
        "Практична робота № 1-2: Результати стохастичного моделювання",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Блок 1: ЗВЧ (логарифмічна шкала X)
    ax1 = axes[0, 0]
    ns1 = [r.n for r in block1_results]
    freqs1 = [r.frequency for r in block1_results]
    ax1.plot(ns1, freqs1, marker="o", linewidth=2, color="#1f77b4", label="Частота W(A) = M/N")
    ax1.axhline(p, color="#d62728", linestyle="--", linewidth=1.8, label=f"Теорія P(A) = {p}")
    ax1.set_xscale("log")
    ax1.set_xlabel("Кількість випробувань N (log)")
    ax1.set_ylabel("Ймовірність / Частота")
    ax1.set_title("Блок 1. Закон великих чисел (Бернуллі)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9)

    # 2. Блок 2 (Варіант 4): Задача про зустріч
    ax2 = axes[0, 1]
    inside_pts, outside_pts = sample_meeting_points(count=2_000, seed=DEFAULT_SEED)
    ax2.scatter(
        [pt[0] for pt in outside_pts],
        [pt[1] for pt in outside_pts],
        s=7,
        alpha=0.45,
        color="#7f8c8d",
        label="Без зустрічі (|x − y| > 10)",
    )
    ax2.scatter(
        [pt[0] for pt in inside_pts],
        [pt[1] for pt in inside_pts],
        s=9,
        alpha=0.75,
        color="#2ca02c",
        label="Зустріч (|x − y| ≤ 10)",
    )
    ax2.plot([0, T_WINDOW - TAU], [TAU, T_WINDOW], color="#145a32", linewidth=1.5, linestyle="--")
    ax2.plot([TAU, T_WINDOW], [0, T_WINDOW - TAU], color="#145a32", linewidth=1.5, linestyle="--")
    ax2.set_xlim(0, T_WINDOW)
    ax2.set_ylim(0, T_WINDOW)
    ax2.set_xlabel("Час приходу запиту x (хв)")
    ax2.set_ylabel("Час приходу запиту y (хв)")
    ax2.set_title(f"Блок 2 (Вар. 4). Задача про зустріч (P = 11/36 ≈ {theoretical_meeting_probability():.3f})")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5)

    # 3. Блок 3: Оцінка π методом Монте-Карло
    ax3 = axes[1, 0]
    ns3 = [r.n for r in block3_results]
    pis3 = [r.pi_estimate for r in block3_results]
    ax3.plot(ns3, pis3, marker="s", linewidth=2, color="#9467bd", label="Оцінка π ≈ 4·M/N")
    ax3.axhline(math.pi, color="#d62728", linestyle="--", linewidth=1.8, label=f"math.pi ≈ {math.pi:.5f}")
    ax3.set_xscale("log")
    ax3.set_xlabel("Кількість точок N (log)")
    ax3.set_ylabel("Оцінка числа π")
    ax3.set_title("Блок 3. Збіжність оцінки π (Монте-Карло)")
    ax3.grid(True, which="both", linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=9)

    # 4. Блок 4 (Варіант 3): Класи API-відповідей
    ax4 = axes[1, 1]
    labels4 = [r.code_class for r in block4_stats]
    probs4 = [r.probability for r in block4_stats]
    colors4 = ["#2e86de", "#f39c12", "#e74c3c"]
    bars = ax4.bar(labels4, probs4, color=colors4, width=0.5, edgecolor="#2c3e50")
    for bar, row in zip(bars, block4_stats):
        ax4.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02,
            f"{row.probability:.2f} ({row.percent:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax4.set_ylim(0, 1.12)
    ax4.set_xlabel("Клас HTTP-відповідей API")
    ax4.set_ylabel("Статистична ймовірність W")
    ax4.set_title("Блок 4 (Вар. 3). Розподіл 10 000 API-запитів")
    ax4.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _plot_fallback_with_pymupdf(
    block1_results: list[BernoulliResult],
    block3_results: list[PiResult],
    block4_stats: list[ApiClassResult],
    p: float,
    output_path: Path,
) -> Path | None:
    """Резервна генерація SVG -> PNG через PyMuPDF, якщо matplotlib не встановлено."""
    try:
        import pymupdf  # type: ignore
    except ImportError:
        print("[Увага] matplotlib і PyMuPDF не встановлено — графік не збережено.")
        return None

    W, H = 1600, 1120
    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>'
        'text { font-family: "DejaVu Sans", Arial, sans-serif; fill: #1f2937; }'
        '.title { font-size: 24px; font-weight: bold; }'
        '.subtitle { font-size: 17px; font-weight: bold; fill: #111827; }'
        '.axis { font-size: 13px; fill: #374151; }'
        '.tick { font-size: 12px; fill: #4b5563; }'
        '.legend { font-size: 12.5px; fill: #1f2937; }'
        '</style>',
        f'<text x="{W/2}" y="40" text-anchor="middle" class="title">'
        'Практична робота № 1-2: Результати стохастичного моделювання</text>',
    ]

    def draw_panel_frame(px: float, py: float, pw: float, ph: float, title: str) -> None:
        svg_parts.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" '
            'fill="#f9fafb" stroke="#d1d5db" stroke-width="1.2"/>'
        )
        svg_parts.append(
            f'<text x="{px + pw/2}" y="{py + 28}" text-anchor="middle" class="subtitle">{title}</text>'
        )

    # Panel 1: Block 1 (LLN)
    p1x, p1y, pw, ph = 35, 65, 745, 490
    draw_panel_frame(p1x, p1y, pw, ph, "Блок 1. Закон великих чисел (Бернуллі, P(A) = 0.35)")
    gx, gy, gw, gh = p1x + 85, p1y + 52, pw - 115, ph - 125
    svg_parts.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#9ca3af"/>')
    y_min1, y_max1 = 0.25, 0.55
    for val in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
        yy = gy + gh - (val - y_min1) / (y_max1 - y_min1) * gh
        svg_parts.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx+gw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg_parts.append(f'<text x="{gx-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{val:.2f}</text>')
    min_log1, max_log1 = math.log10(block1_results[0].n), math.log10(block1_results[-1].n)
    pts1 = []
    for r in block1_results:
        xx = gx + (math.log10(r.n) - min_log1) / (max_log1 - min_log1) * gw
        yy = gy + gh - (r.frequency - y_min1) / (y_max1 - y_min1) * gh
        pts1.append((xx, yy))
        svg_parts.append(f'<line x1="{xx:.1f}" y1="{gy}" x2="{xx:.1f}" y2="{gy+gh}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        exp_n = int(round(math.log10(r.n)))
        sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
        svg_parts.append(f'<text x="{xx:.1f}" y="{gy+gh+20}" text-anchor="middle" class="tick">10{str(exp_n).translate(sup_map)}</text>')
    y_p = gy + gh - (p - y_min1) / (y_max1 - y_min1) * gh
    svg_parts.append(f'<line x1="{gx}" y1="{y_p:.1f}" x2="{gx+gw}" y2="{y_p:.1f}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="8,5"/>')
    poly1 = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts1)
    svg_parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2.6" points="{poly1}"/>')
    for x, y in pts1:
        svg_parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    svg_parts.append(f'<text x="{gx+gw/2}" y="{gy+gh+48}" text-anchor="middle" class="axis">Кількість випробувань N (логарифмічна шкала)</text>')
    svg_parts.append(f'<text x="{p1x+24}" y="{gy+gh/2}" text-anchor="middle" class="axis" transform="rotate(-90 {p1x+24} {gy+gh/2})">Відносна частота W(A)</text>')
    # Legend 1
    lx, ly = gx + gw - 255, gy + 14
    svg_parts.append(f'<rect x="{lx}" y="{ly}" width="242" height="54" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#d1d5db"/>')
    svg_parts.append(f'<line x1="{lx+12}" y1="{ly+18}" x2="{lx+38}" y2="{ly+18}" stroke="#2563eb" stroke-width="2.6"/>')
    svg_parts.append(f'<circle cx="{lx+25}" cy="{ly+18}" r="4" fill="#2563eb"/>')
    svg_parts.append(f'<text x="{lx+46}" y="{ly+22}" class="legend">Частота W(A) = M/N</text>')
    svg_parts.append(f'<line x1="{lx+12}" y1="{ly+40}" x2="{lx+38}" y2="{ly+40}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>')
    svg_parts.append(f'<text x="{lx+46}" y="{ly+44}" class="legend">Теорія P(A) = {p:.2f}</text>')

    # Panel 2: Block 2 Variant 4 (Meeting Problem)
    p2x, p2y = 820, 65
    draw_panel_frame(p2x, p2y, pw, ph, "Блок 2 (Вар. 4). Задача про зустріч (T = 60, τ = 10)")
    gx2, gy2, gw2, gh2 = p2x + 125, p2y + 52, 365, 365
    svg_parts.append(f'<rect x="{gx2}" y="{gy2}" width="{gw2}" height="{gh2}" fill="#ffffff" stroke="#9ca3af"/>')
    # Shaded theoretical meeting band
    def mx(v: float) -> float:
        return gx2 + (v / T_WINDOW) * gw2
    def my(v: float) -> float:
        return gy2 + gh2 - (v / T_WINDOW) * gh2
    band_pts = [
        (mx(0), my(0)),
        (mx(0), my(TAU)),
        (mx(T_WINDOW - TAU), my(T_WINDOW)),
        (mx(T_WINDOW), my(T_WINDOW)),
        (mx(T_WINDOW), my(T_WINDOW - TAU)),
        (mx(TAU), my(0)),
    ]
    svg_parts.append(
        '<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in band_pts) +
        '" fill="#dcfce7" fill-opacity="0.7" stroke="none"/>'
    )
    for t_val in [0, 10, 20, 30, 40, 50, 60]:
        tx, ty = mx(t_val), my(t_val)
        svg_parts.append(f'<line x1="{tx:.1f}" y1="{gy2}" x2="{tx:.1f}" y2="{gy2+gh2}" stroke="#e5e7eb" stroke-dasharray="2,3"/>')
        svg_parts.append(f'<line x1="{gx2}" y1="{ty:.1f}" x2="{gx2+gw2}" y2="{ty:.1f}" stroke="#e5e7eb" stroke-dasharray="2,3"/>')
        svg_parts.append(f'<text x="{tx:.1f}" y="{gy2+gh2+18}" text-anchor="middle" class="tick">{t_val}</text>')
        svg_parts.append(f'<text x="{gx2-10}" y="{ty+4:.1f}" text-anchor="end" class="tick">{t_val}</text>')
    inside_pts, outside_pts = sample_meeting_points(count=1_200, seed=DEFAULT_SEED)
    for x, y in outside_pts:
        svg_parts.append(f'<circle cx="{mx(x):.1f}" cy="{my(y):.1f}" r="2.1" fill="#6b7280" fill-opacity="0.45"/>')
    for x, y in inside_pts:
        svg_parts.append(f'<circle cx="{mx(x):.1f}" cy="{my(y):.1f}" r="2.3" fill="#16a34a" fill-opacity="0.75"/>')
    svg_parts.append(f'<line x1="{mx(0):.1f}" y1="{my(TAU):.1f}" x2="{mx(T_WINDOW-TAU):.1f}" y2="{my(T_WINDOW):.1f}" stroke="#14532d" stroke-width="1.8" stroke-dasharray="6,4"/>')
    svg_parts.append(f'<line x1="{mx(TAU):.1f}" y1="{my(0):.1f}" x2="{mx(T_WINDOW):.1f}" y2="{my(T_WINDOW-TAU):.1f}" stroke="#14532d" stroke-width="1.8" stroke-dasharray="6,4"/>')
    svg_parts.append(f'<text x="{gx2+gw2/2}" y="{gy2+gh2+44}" text-anchor="middle" class="axis">Час приходу запиту x (хв)</text>')
    svg_parts.append(f'<text x="{gx2-45}" y="{gy2+gh2/2}" text-anchor="middle" class="axis" transform="rotate(-90 {gx2-45} {gy2+gh2/2})">Час приходу запиту y (хв)</text>')
    # Legend 2
    l2x, l2y = gx2 + gw2 + 16, gy2 + 12
    svg_parts.append(f'<rect x="{l2x}" y="{l2y}" width="182" height="92" rx="5" fill="#ffffff" stroke="#d1d5db"/>')
    svg_parts.append(f'<circle cx="{l2x+16}" cy="{l2y+20}" r="4.5" fill="#16a34a"/>')
    svg_parts.append(f'<text x="{l2x+28}" y="{l2y+24}" class="legend">Зустріч (|x−y| ≤ 10)</text>')
    svg_parts.append(f'<circle cx="{l2x+16}" cy="{l2y+44}" r="4.5" fill="#6b7280"/>')
    svg_parts.append(f'<text x="{l2x+28}" y="{l2y+48}" class="legend">Без зустрічі</text>')
    svg_parts.append(f'<text x="{l2x+12}" y="{l2y+74}" class="legend">Теорія: P = 11/36 ≈ 0.306</text>')

    # Panel 3: Block 3 (Monte Carlo Pi)
    p3x, p3y = 35, 585
    draw_panel_frame(p3x, p3y, pw, ph, "Блок 3. Збіжність оцінки π методом Монте-Карло")
    gx3, gy3, gw3, gh3 = p3x + 85, p3y + 52, pw - 115, ph - 125
    svg_parts.append(f'<rect x="{gx3}" y="{gy3}" width="{gw3}" height="{gh3}" fill="#ffffff" stroke="#9ca3af"/>')
    pis_all = [r.pi_estimate for r in block3_results] + [math.pi]
    y_min3 = math.floor((min(pis_all) - 0.06) * 10) / 10
    y_max3 = math.ceil((max(pis_all) + 0.06) * 10) / 10
    steps3 = 6
    for i in range(steps3 + 1):
        val = y_min3 + (y_max3 - y_min3) * i / steps3
        yy = gy3 + gh3 - (val - y_min3) / (y_max3 - y_min3) * gh3
        svg_parts.append(f'<line x1="{gx3}" y1="{yy:.1f}" x2="{gx3+gw3}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg_parts.append(f'<text x="{gx3-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{val:.2f}</text>')
    min_log3, max_log3 = math.log10(block3_results[0].n), math.log10(block3_results[-1].n)
    pts3 = []
    for r in block3_results:
        xx = gx3 + (math.log10(r.n) - min_log3) / (max_log3 - min_log3) * gw3
        yy = gy3 + gh3 - (r.pi_estimate - y_min3) / (y_max3 - y_min3) * gh3
        pts3.append((xx, yy))
    for exp_n in [2, 3, 4, 5, 6]:
        xx = gx3 + (exp_n - min_log3) / (max_log3 - min_log3) * gw3
        svg_parts.append(f'<line x1="{xx:.1f}" y1="{gy3}" x2="{xx:.1f}" y2="{gy3+gh3}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        sup_map = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
        svg_parts.append(f'<text x="{xx:.1f}" y="{gy3+gh3+20}" text-anchor="middle" class="tick">10{str(exp_n).translate(sup_map)}</text>')
    y_pi = gy3 + gh3 - (math.pi - y_min3) / (y_max3 - y_min3) * gh3
    svg_parts.append(f'<line x1="{gx3}" y1="{y_pi:.1f}" x2="{gx3+gw3}" y2="{y_pi:.1f}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="8,5"/>')
    poly3 = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts3)
    svg_parts.append(f'<polyline fill="none" stroke="#7c3aed" stroke-width="2.6" points="{poly3}"/>')
    for x, y in pts3:
        svg_parts.append(f'<rect x="{x-4.5:.1f}" y="{y-4.5:.1f}" width="9" height="9" fill="#7c3aed" stroke="#ffffff" stroke-width="1.3"/>')
    svg_parts.append(f'<text x="{gx3+gw3/2}" y="{gy3+gh3+48}" text-anchor="middle" class="axis">Кількість випадкових точок N (логарифмічна шкала)</text>')
    svg_parts.append(f'<text x="{p3x+24}" y="{gy3+gh3/2}" text-anchor="middle" class="axis" transform="rotate(-90 {p3x+24} {gy3+gh3/2})">Оцінка числа π</text>')
    l3x, l3y = gx3 + gw3 - 255, gy3 + gh3 - 68
    svg_parts.append(f'<rect x="{l3x}" y="{l3y}" width="242" height="54" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="#d1d5db"/>')
    svg_parts.append(f'<line x1="{l3x+12}" y1="{l3y+18}" x2="{l3x+38}" y2="{l3y+18}" stroke="#7c3aed" stroke-width="2.6"/>')
    svg_parts.append(f'<rect x="{l3x+21}" y="{l3y+14}" width="8" height="8" fill="#7c3aed"/>')
    svg_parts.append(f'<text x="{l3x+46}" y="{l3y+22}" class="legend">Оцінка π ≈ 4·M/N</text>')
    svg_parts.append(f'<line x1="{l3x+12}" y1="{l3y+40}" x2="{l3x+38}" y2="{l3y+40}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>')
    svg_parts.append(f'<text x="{l3x+46}" y="{l3y+44}" class="legend">math.pi ≈ {math.pi:.5f}</text>')

    # Panel 4: Block 4 Variant 3 (API)
    p4x, p4y = 820, 585
    draw_panel_frame(p4x, p4y, pw, ph, "Блок 4 (Вар. 3). Статистичні ймовірності класів API")
    gx4, gy4, gw4, gh4 = p4x + 85, p4y + 52, pw - 115, ph - 125
    svg_parts.append(f'<rect x="{gx4}" y="{gy4}" width="{gw4}" height="{gh4}" fill="#ffffff" stroke="#9ca3af"/>')
    for val in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = gy4 + gh4 - (val / 1.1) * gh4
        svg_parts.append(f'<line x1="{gx4}" y1="{yy:.1f}" x2="{gx4+gw4}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        svg_parts.append(f'<text x="{gx4-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')
    bar_colors = ["#2563eb", "#f59e0b", "#dc2626"]
    bar_w = 110
    spacing = gw4 / len(block4_stats)
    for idx, row in enumerate(block4_stats):
        cx = gx4 + spacing * (idx + 0.5)
        bh = (row.probability / 1.1) * gh4
        by = gy4 + gh4 - bh
        svg_parts.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
            f'fill="{bar_colors[idx]}" stroke="#1f2937" stroke-width="1"/>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{by - 10:.1f}" text-anchor="middle" class="subtitle">'
            f'{row.probability:.2f} ({row.percent:.0f}%)</text>'
        )
        svg_parts.append(
            f'<text x="{cx:.1f}" y="{gy4+gh4+22}" text-anchor="middle" class="axis">{row.code_class}</text>'
        )
    svg_parts.append(f'<text x="{gx4+gw4/2}" y="{gy4+gh4+48}" text-anchor="middle" class="axis">Клас HTTP-відповідей (усього 10 000 запитів)</text>')
    svg_parts.append(f'<text x="{p4x+24}" y="{gy4+gh4/2}" text-anchor="middle" class="axis" transform="rotate(-90 {p4x+24} {gy4+gh4/2})">Статистична ймовірність W</text>')

    svg_parts.append("</svg>")
    svg_bytes = "\n".join(svg_parts).encode("utf-8")

    doc = pymupdf.open(stream=svg_bytes, filetype="svg")
    page = doc[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
    pix.save(str(output_path))
    doc.close()
    return output_path


def main() -> None:
    block1_results = simulate_bernoulli_trials(p=DEFAULT_P, seed=DEFAULT_SEED)
    print_block1_table(block1_results, p=DEFAULT_P)

    print()
    block2_results = simulate_meeting_problem(seed=DEFAULT_SEED)
    print_block2_table(block2_results)

    block3_results = simulate_pi_monte_carlo(seed=DEFAULT_SEED)
    print_block3_table(block3_results)

    block4_stats, block4_sim = analyze_block4_api(seed=DEFAULT_SEED)
    print_block4_table(block4_stats, block4_sim)

    saved = plot_all_results(
        block1_results=block1_results,
        block3_results=block3_results,
        block4_stats=block4_stats,
        p=DEFAULT_P,
    )
    if saved is not None:
        print(f"\nЗведені графіки збережено у: {saved}")


if __name__ == "__main__":
    main()
