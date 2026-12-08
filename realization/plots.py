"""Построение графиков и печать таблиц результатов."""
import numpy as np
import matplotlib.pyplot as plt
from realization.config import RESULTS_DIR, SHOW_PLOTS


def prepare_results_dir():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save_figure(fig, filename):
    """Единообразное сохранение графика и его необязательный показ."""
    prepare_results_dir()
    fig.savefig(RESULTS_DIR / filename, dpi=220, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def _make_grid(func, bounds, points=180):
    """Вычисляет значения двумерной целевой функции на сетке."""
    x = np.linspace(bounds[0][0], bounds[0][1], points)
    y = np.linspace(bounds[1][0], bounds[1][1], points)
    X, Y = np.meshgrid(x, y)
    Z = np.empty_like(X, dtype=float)
    for i in range(points):
        for j in range(points):
            Z[i, j] = func.f(np.array([X[i, j], Y[i, j]]))
    return X, Y, Z


def plot_trajectory(func, trajectory, bounds, title, filename, true_min=None):
    """Линии уровня функции и траектория оптимизации."""
    trajectory = np.asarray(trajectory, dtype=float)
    X, Y, Z = _make_grid(func, bounds)
    fig, ax = plt.subplots(figsize=(9, 7))
    levels = np.geomspace(max(float(np.nanmin(Z[Z > 0])) if np.any(Z > 0) else 1e-8, 1e-8),
                          max(float(np.nanmax(Z)), 1.0), 35)
    try:
        contour = ax.contour(X, Y, Z, levels=levels, cmap="viridis", linewidths=0.65)
    except ValueError:
        contour = ax.contour(X, Y, Z, levels=35, cmap="viridis", linewidths=0.65)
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


def print_table(headers, rows, title=None):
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
    print("|" + "|".join(" " + str(h).ljust(widths[i]) + " " for i, h in enumerate(headers)) + "|")
    print(line)
    for row in rendered:
        print("|" + "|".join(" " + row[i].ljust(widths[i]) + " " for i in range(len(headers))) + "|")
    print(line)

_save_figure = save_figure
