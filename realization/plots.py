"""Построение графиков и печать таблиц результатов."""

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike, NDArray

from realization.paths import RESULTS_DIR, SHOW_PLOTS


def prepare_results_dir() -> None:
    """Создаёт каталог для сохранения графиков, если его ещё нет."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig: Any, filename: str) -> None:
    """Единообразное сохранение графика и его необязательный показ."""
    prepare_results_dir()
    fig.savefig(RESULTS_DIR / filename, dpi=220, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def _make_grid(
    func: Any, bounds: Sequence[tuple[float, float]], points: int = 80
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Вычисляет значения двумерной целевой функции на сетке."""
    x = np.linspace(bounds[0][0], bounds[0][1], points)
    y = np.linspace(bounds[1][0], bounds[1][1], points)
    x_grid, y_grid = np.meshgrid(x, y)
    function_values = np.empty_like(x_grid, dtype=float)
    for i in range(points):
        for j in range(points):
            function_values[i, j] = func.f(np.array([x_grid[i, j], y_grid[i, j]]))
    return x_grid, y_grid, function_values


def plot_trajectory(
    func: Any,
    trajectory: ArrayLike,
    bounds: Sequence[tuple[float, float]],
    title: str,
    filename: str,
    true_min: ArrayLike | None = None,
) -> None:
    """Линии уровня функции и траектория оптимизации."""
    trajectory = np.asarray(trajectory, dtype=float)
    x_grid, y_grid, function_values = _make_grid(func, bounds)
    fig, ax = plt.subplots(figsize=(9, 7))
    levels = np.geomspace(
        max(
            float(np.nanmin(function_values[function_values > 0]))
            if np.any(function_values > 0)
            else 1e-8,
            1e-8,
        ),
        max(float(np.nanmax(function_values)), 1.0),
        35,
    )
    try:
        contour = ax.contour(
            x_grid,
            y_grid,
            function_values,
            levels=levels,
            cmap="viridis",
            linewidths=0.65,
        )
    except ValueError:
        contour = ax.contour(
            x_grid, y_grid, function_values, levels=35, cmap="viridis", linewidths=0.65
        )
    ax.clabel(contour, inline=True, fontsize=7)
    ax.plot(trajectory[:, 0], trajectory[:, 1], "r.-", ms=3, lw=1.0, label="Траектория")
    ax.scatter(*trajectory[0], marker="o", s=65, label="Начальная точка", zorder=4)
    ax.scatter(*trajectory[-1], marker="s", s=65, label="Найденная точка", zorder=4)
    if true_min is not None:
        ax.scatter(*true_min, marker="*", s=180, label="Известный минимум", zorder=5)
    ax.set(xlabel="x", ylabel="y", title=title)
    ax.grid(alpha=0.2)
    ax.legend()
    save_figure(fig, filename)


def print_table(
    headers: Sequence[str], rows: Sequence[Sequence[Any]], title: str | None = None
) -> None:
    """Печатает компактную таблицу результатов в консоль."""
    if title:
        print("\n" + title)
    widths = [len(str(h)) for h in headers]
    rendered = [[str(value) for value in row] for row in rows]
    for row in rendered:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(line)
    print(
        "|"
        + "|".join(" " + str(h).ljust(widths[i]) + " " for i, h in enumerate(headers))
        + "|"
    )
    print(line)
    for row in rendered:
        print(
            "|"
            + "|".join(" " + row[i].ljust(widths[i]) + " " for i in range(len(headers)))
            + "|"
        )
    print(line)
