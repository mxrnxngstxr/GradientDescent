"""Экспериментальная часть: second task ."""
import numpy as np
from realization.functions import Rosenbrock, Himmelblay
from realization.methods import Nelder_Mead
from realization.plots import plot_trajectory, print_table

def run_second_task():
    """Задание 2: безградиентный метод Нелдера—Мида."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 2. МЕТОД НЕЛДЕРА—МИДА")
    print("=" * 72)
    cases = [
        ("Розенброк", Rosenbrock(), np.array([-1.2, 1.0]),
         [(-2.0, 2.0), (-1.0, 3.0)], np.array([1.0, 1.0])),
        ("Химмельблау", Himmelblay(), np.array([0.5, 0.5]),
         [(-6.0, 6.0), (-6.0, 6.0)], np.array([3.0, 2.0])),
    ]
    rows = []
    for name, func, start, bounds, known_min in cases:
        optimizer = Nelder_Mead(alpha=1.0, beta=0.5, gamma=2.0,
                                sigma=0.5, eps=1e-8, limIter=5000)
        point, value, trajectory = optimizer.optimize(func, start, 5000)
        point = np.asarray(point, dtype=float)
        print(f"{name:14s}: x={point[0]: .8f}, y={point[1]: .8f}, "
              f"f(x)={value:.6e}, итераций={len(trajectory)-1}")
        rows.append([name, f"{point[0]:.7f}", f"{point[1]:.7f}", f"{value:.3e}", len(trajectory)-1])
        plot_trajectory(func, trajectory, bounds,
                        f"{name}: Nelder–Mead; f={value:.3e}",
                        f"task2_nelder_mead_{name.lower()}.png", known_min)

    print_table(["Функция", "x", "y", "f(x, y)", "Итерации"], rows, "Сводка метода Нелдера—Мида")
