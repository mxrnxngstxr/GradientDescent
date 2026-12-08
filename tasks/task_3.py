"""Экспериментальная часть: third task ."""

import matplotlib.pyplot as plt
import numpy as np

from realization.functions import RosenbrockND
from realization.methods import NelderMead
from realization.plots import print_table, save_figure


def run_third_task() -> None:
    """Задание 3: N-мерная функция Розенброка и метод Нелдера—Мида."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 3. N-МЕРНАЯ ФУНКЦИЯ РОЗЕНБРОКА")
    print("=" * 72)
    n = 6
    func = RosenbrockND(n=n)
    start = np.zeros(n, dtype=float)
    optimizer = NelderMead(
        alpha=1.0, beta=0.5, gamma=2.0, sigma=0.5, epsilon=1e-7, max_iterations=6000
    )
    point, value, trajectory = optimizer.optimize(func, start, 6000)
    trajectory = np.asarray(trajectory, dtype=float)
    print(f"Размерность: {n}")
    print(f"Найденная точка: {np.array2string(point, precision=7)}")
    print(f"Значение функции: {value:.8e}")
    print(f"Число итераций: {len(trajectory) - 1}")
    print_table(
        ["Размерность", "f(x*)", "Итерации"],
        [[n, f"{value:.3e}", len(trajectory) - 1]],
        "Результат оптимизации",
    )

    values = np.array([func.f(p) for p in trajectory])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(len(values)), np.maximum(values, 1e-16), lw=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("Итерация")
    ax.set_ylabel("f(x)")
    ax.set_title("Сходимость Nelder–Mead для 6-мерной функции Розенброка")
    ax.grid(alpha=0.25)
    save_figure(fig, "task3_rosenbrock_6d_convergence.png")
