"""Экспериментальная часть: first task ."""
import numpy as np
from realization.functions import Rosenbrock, Himmelblay
from realization.steps import FixLambda
from realization.methods import FGD, CWGD, Newton, Adam
from realization.plots import plot_trajectory, save_figure, print_table

def run_first_task():
    """Задание 1: поиск минимумов Розенброка и Химмельблау."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 1. ГРАДИЕНТНЫЕ МЕТОДЫ И МЕТОД НЬЮТОНА")
    print("=" * 72)

    cases = [
        ("Розенброк", Rosenbrock(), np.array([-1.2, 1.0]),
         [(-2.0, 2.0), (-1.0, 3.0)], np.array([1.0, 1.0])),
        ("Химмельблау", Himmelblay(), np.array([0.5, 0.5]),
         [(-6.0, 6.0), (-6.0, 6.0)], np.array([3.0, 2.0])),
    ]

    for name, func, start, bounds, known_min in cases:
        table_rows = []
        print(f"\n{name}: начальная точка {start}")
        methods = [
            ("Градиентный спуск", FGD(FixLambda(0.001), eps=1e-7, limIter=12000),
             lambda opt: opt.optimize(func, start.copy(), methodGrad="analit")),
            ("Покоординатный спуск", CWGD(FixLambda(0.001), random=False),
             lambda opt: opt.optimize(func, start.copy(), 12000, methodGrad="analit")),
            ("Ньютон", Newton(eps=1e-7, limIter=500, hessian_method="analit"),
             lambda opt: opt.optimize(func, start.copy(), 500, methodGrad="analit")),
            ("Adam", Adam(FixLambda(0.01), b1=0.9, b2=0.999, eps=1e-8),
             lambda opt: opt.optimize(func, start.copy(), 12000, methodGrad="analit")),
        ]

        for method_name, optimizer, call in methods:
            try:
                point, value, trajectory = call(optimizer)
                point = np.asarray(point, dtype=float)
                print(f"{method_name:24s}: x={point[0]: .7f}, y={point[1]: .7f}, "
                      f"f(x)={value:.6e}, итераций={len(trajectory)-1}")
                table_rows.append([method_name, f"{point[0]:.6f}", f"{point[1]:.6f}", f"{value:.3e}", len(trajectory)-1])
                safe_name = method_name.lower().replace(" ", "_")
                plot_trajectory(
                    func, trajectory, bounds,
                    f"{name}: {method_name}; f={value:.3e}",
                    f"task1_{name.lower()}_{safe_name}.png", known_min,
                )
            except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
                print(f"{method_name}: метод завершился с ошибкой: {exc}")
        print_table(["Метод", "x", "y", "f(x, y)", "Итерации"], table_rows, f"Сводка: {name}")

