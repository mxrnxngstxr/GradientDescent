"""Градиентные, адаптивные и методы второго порядка."""

import numpy as np

from realization.functions import Himmelblay, Rastrigin, Rosenbrock
from realization.methods import (
    BFGS,
    CWGD,
    FGD,
    AdaGrad,
    Adam,
    MomentumGD,
    NesterovGD,
    Newton,
    RMSprop,
)
from realization.plots import plot_trajectory, print_table
from realization.steps import FixLambda, TernarySearch


def run_first_task() -> None:
    """Запускает сравнение методов первого порядка и метода Ньютона."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 1. ГРАДИЕНТНЫЕ МЕТОДЫ, НЬЮТОН И BFGS")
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
    # Методы первого порядка. Для всех трёх функций используется одинаковая
    # начальная точка и единый формат сохранения траекторий.
    for fname, func, start, bounds, known_min in cases:
        print(f"\n{fname}")
        algorithms = [
            (
                "Градиентный спуск",
                FGD(FixLambda(0.001), 1e-7, 3000),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), "analit"
                ),
                "градиентный_спуск",
            ),
            (
                "Покомпонентный (случайный)",
                CWGD(FixLambda(0.001), random=True),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "покоординатный_случайный",
            ),
            (
                "Покомпонентный (послед.)",
                CWGD(FixLambda(0.001), random=False),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "покоординатный_последовательный",
            ),
            (
                "Momentum",
                MomentumGD(
                    TernarySearch(max_step_size=0.1, epsilon=1e-5),
                    momentum_coefficient=0.9,
                    epsilon=1e-7,
                    max_iterations=3000,
                ),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "momentum",
            ),
            (
                "Нестеров",
                NesterovGD(
                    FixLambda(0.0005),
                    momentum_coefficient=0.9,
                    epsilon=1e-7,
                    max_iterations=3000,
                ),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "nesterov",
            ),
            (
                "AdaGrad",
                AdaGrad(FixLambda(0.03), epsilon=1e-8, max_iterations=3000),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "adagrad",
            ),
            (
                "RMSprop",
                RMSprop(FixLambda(0.001), gamma=0.9, epsilon=1e-8, max_iterations=3000),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "rmsprop",
            ),
            (
                "Adam",
                Adam(
                    FixLambda(0.01),
                    beta_1=0.9,
                    beta_2=0.999,
                    epsilon=1e-8,
                    max_iterations=3000,
                ),
                lambda o, func=func, start=start: o.optimize(
                    func, start.copy(), 3000, "analit"
                ),
                "adam",
            ),
        ]
        rows = []
        for label, opt, run, suffix in algorithms:
            try:
                point, value, trajectory = run(opt)
                trajectory = np.asarray(trajectory, dtype=float)
                rows.append([label, f"{value:.3e}", len(trajectory) - 1])
                # Для Розенброка и Химмельблау формируем именно те панели,
                # которые приведены в соответствующих подразделах отчёта.
                if fname != "Растригин" or suffix in (
                    "градиентный_спуск",
                    "покоординатный_последовательный",
                    "momentum",
                    "nesterov",
                    "adagrad",
                    "rmsprop",
                    "adam",
                ):
                    plot_trajectory(
                        func,
                        trajectory,
                        bounds,
                        f"{fname}: {label}; f={value:.3e}",
                        f"task1_{fname.lower()}_{suffix}.png",
                        known_min,
                    )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                print(f"{label}: пропуск графика ({exc})")
        print_table(["Метод", "f(x*)", "Итерации"], rows, f"Результаты для {fname}")

    # Ньютон: аналитический и численный гессиан на Химмельблау,
    # а также аналитический на Растригине.
    newton_cases = [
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
    for fname, func, start, bounds, minimum in newton_cases:
        variants = (
            [("analit", "аналитический"), ("numeric", "численный")]
            if fname == "Химмельблау"
            else [("analit", "аналитический")]
        )
        for hmethod, label in variants:
            opt = Newton(epsilon=1e-7, max_iterations=500, hessian_method=hmethod)
            try:
                p, val, tr = opt.optimize(
                    func, start.copy(), 500, gradient_method="analit"
                )
                plot_trajectory(
                    func,
                    tr,
                    bounds,
                    f"Ньютон ({label} гессиан): {fname}",
                    f"task1_newton_{fname.lower()}_{hmethod}.png",
                    minimum,
                )
                print(f"Ньютон, {fname}, {label}: f={val:.4e}, итераций={len(tr) - 1}")
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                print(f"Ньютон, {fname}, {label}: {exc}")

    # BFGS для двух функций из отчёта.
    for fname, func, start, bounds, minimum in [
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
    ]:
        opt = BFGS(
            TernarySearch(max_step_size=0.1, epsilon=1e-5),
            epsilon=1e-6,
            max_iterations=3000,
        )
        try:
            p, val, tr = opt.optimize(
                func, start.copy(), 3000, gradient_method="analit"
            )
            plot_trajectory(
                func,
                tr,
                bounds,
                f"BFGS: {fname}; f={val:.3e}",
                f"task1_bfgs_{fname.lower()}.png",
                minimum,
            )
            print(f"BFGS, {fname}: f={val:.4e}, итераций={len(tr) - 1}")
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            print(f"BFGS, {fname}: {exc}")
