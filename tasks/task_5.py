"""Метод роя частиц: графики для функций из раздела 3.12."""

import matplotlib.pyplot as plt
import numpy as np

from realization.functions import Himmelblay, Rastrigin, Rosenbrock
from realization.methods import PSO
from realization.plots import plot_trajectory, print_table, save_figure


def run_pso_task() -> None:
    """Запускает PSO на тестовых функциях и сохраняет графики."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 5. МЕТОД РОЯ ЧАСТИЦ (PSO)")
    print("=" * 72)
    cases = [
        (
            "Розенброк",
            Rosenbrock(),
            np.array([-1.2, 1.0]),
            [(-2, 2), (-1, 3)],
            np.array([1.0, 1.0]),
        ),
        (
            "Химмельблау",
            Himmelblay(),
            np.array([0.5, 0.5]),
            [(-6, 6), (-6, 6)],
            np.array([3.0, 2.0]),
        ),
        (
            "Растригин",
            Rastrigin(),
            np.array([3.5, 3.5]),
            [(-5.12, 5.12), (-5.12, 5.12)],
            np.array([0.0, 0.0]),
        ),
    ]
    rows = []
    for name, func, start, bounds, minimum in cases:
        np.random.seed(42)
        optimizer = PSO(
            n_particles=25,
            xi=0.01,
            gamma=1.0,
            u_max=0.5,
            epsilon=1e-8,
            max_iterations=350,
        )
        point, value, history = optimizer.optimize(
            func, start, max_iterations=350, bounds=bounds
        )
        # Сохраняем траекторию лучшей найденной частицы на каждой итерации.
        best_path = np.asarray(history["X_GB"] + [point], dtype=float)
        rows.append([name, f"{value:.4e}", len(history["F_GB"])])
        plot_trajectory(
            func,
            best_path,
            bounds,
            f"PSO: {name}; f={value:.3e}",
            f"task5_pso_{name.lower()}.png",
            minimum,
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        best_values = np.minimum.accumulate(np.asarray(history["F_GB"], dtype=float))
        ax.plot(np.arange(len(best_values)), best_values, lw=1.8)
        ax.set_yscale("log")
        ax.set(
            xlabel="Итерация",
            ylabel="Лучшее значение f(x)",
            title=f"Сходимость PSO: {name}",
        )
        ax.grid(alpha=0.25)
        save_figure(fig, f"task5_pso_{name.lower()}_convergence.png")
    print_table(["Функция", "f(x*)", "Итерации"], rows, "Результаты PSO")
