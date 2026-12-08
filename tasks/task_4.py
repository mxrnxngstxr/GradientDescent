"""Экспериментальная часть: fourth task ."""

import matplotlib.pyplot as plt
import numpy as np

from realization.functions import ExponentialFit, Rosenbrock
from realization.methods import GaussNewton, GradientDescent, LevenbergMarquardt
from realization.paths import RANDOM_SEED
from realization.plots import plot_trajectory, print_table, save_figure
from realization.steps import FixLambda


def run_fourth_task() -> None:
    """Задание 4: Гаусс—Ньютон и Левенберг—Марквардт для МНК."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 4. НЕЛИНЕЙНЫЙ МЕТОД НАИМЕНЬШИХ КВАДРАТОВ")
    print("=" * 72)

    # Синтетические измерения экспоненциальной модели a*exp(-b*x)+c.
    rng = np.random.default_rng(RANDOM_SEED)
    a_true, b_true, c_true = 5.0, 0.8, 1.0
    x_data = np.linspace(0.0, 5.0, 35)
    y_clean = a_true * np.exp(-b_true * x_data) + c_true
    y_data = y_clean + rng.normal(0.0, 0.25, size=x_data.size)

    problem = ExponentialFit(x_data, y_data)
    start = np.array([6.0, 1.0, 0.5])

    # Для обоих методов используется одна и та же функция суммы квадратов невязок.
    gn = GaussNewton(FixLambda(1.0), epsilon=1e-9, max_iterations=100)
    theta_gn, f_gn, traj_gn, hist_gn = gn.optimize(problem, start.copy())

    lm = LevenbergMarquardt(lambda_init=0.01, epsilon=1e-9, max_iterations=150)
    theta_lm, f_lm, traj_lm = lm.optimize(problem, start.copy())

    print("Истинные параметры:", (a_true, b_true, c_true))
    print(
        f"Гаусс—Ньютон:          {np.array2string(theta_gn, precision=7)}, SSE={f_gn:.7f}"
    )
    print(
        f"Левенберг—Марквардт:   {np.array2string(theta_lm, precision=7)}, SSE={f_lm:.7f}"
    )
    print_table(
        ["Метод", "a", "b", "c", "SSE"],
        [
            ["Гаусс—Ньютон", *[f"{v:.6f}" for v in theta_gn], f"{f_gn:.6f}"],
            ["Левенберг—Марквардт", *[f"{v:.6f}" for v in theta_lm], f"{f_lm:.6f}"],
        ],
        "Результаты аппроксимации",
    )

    x_plot = np.linspace(x_data.min(), x_data.max(), 300)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x_data, y_data, s=28, label="Экспериментальные данные", zorder=3)
    ax.plot(
        x_plot,
        a_true * np.exp(-b_true * x_plot) + c_true,
        "k--",
        lw=1.8,
        label="Истинная модель",
    )
    ax.plot(
        x_plot,
        problem.model(theta_gn, x_plot),
        lw=2,
        label=f"Гаусс—Ньютон (SSE={f_gn:.3f})",
    )
    ax.plot(
        x_plot,
        problem.model(theta_lm, x_plot),
        lw=2,
        label=f"Левенберг—Марквардт (SSE={f_lm:.3f})",
    )
    ax.set(xlabel="x", ylabel="y", title="Аппроксимация экспоненциальной зависимости")
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_exponential_fit.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(len(hist_gn)), np.maximum(hist_gn, 1e-16), label="Гаусс—Ньютон")
    ax.plot(
        np.arange(len(traj_lm)),
        np.maximum([problem.f(p) for p in traj_lm], 1e-16),
        label="Левенберг—Марквардт",
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма квадратов невязок",
        title="Сравнение сходимости методов",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_convergence.png")
    # Дополнительный эксперимент раздела 3.11: минимизация функции
    # Розенброка как суммы квадратов двух невязок.
    rosen = Rosenbrock()
    start_rosen = np.array([-1.2, 1.0])
    bounds_rosen = [(-2.0, 2.0), (-1.0, 3.0)]
    gd = GradientDescent(FixLambda(0.03), epsilon=1e-7, max_iterations=20000)
    p_gd, v_gd, tr_gd, hist_gd = gd.optimize(rosen, start_rosen.copy())
    gn_r = GaussNewton(FixLambda(1.0), epsilon=1e-8, max_iterations=200)
    p_gn, v_gn, tr_gn, hist_gn_r = gn_r.optimize(rosen, start_rosen.copy())
    lm_r = LevenbergMarquardt(lambda_init=0.01, epsilon=1e-8, max_iterations=300)
    p_lm, v_lm, tr_lm = lm_r.optimize(rosen, start_rosen.copy())
    plot_trajectory(
        rosen,
        tr_gd,
        bounds_rosen,
        f"Градиентный спуск: Розенброк; f={v_gd:.3e}",
        "task4_rosenbrock_gradient_descent.png",
        np.array([1.0, 1.0]),
    )
    plot_trajectory(
        rosen,
        tr_gn,
        bounds_rosen,
        f"Гаусс—Ньютон: Розенброк; f={v_gn:.3e}",
        "task4_rosenbrock_gauss_newton.png",
        np.array([1.0, 1.0]),
    )
    plot_trajectory(
        rosen,
        tr_lm,
        bounds_rosen,
        f"Левенберг—Марквардт: Розенброк; f={v_lm:.3e}",
        "task4_rosenbrock_lm.png",
        np.array([1.0, 1.0]),
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        np.arange(len(hist_gd)), np.maximum(hist_gd, 1e-16), label="Градиентный спуск"
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма квадратов невязок",
        title="Сходимость градиентного спуска на функции Розенброка",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_rosenbrock_gradient_convergence.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        np.arange(len(hist_gn_r)), np.maximum(hist_gn_r, 1e-16), label="Гаусс—Ньютон"
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма квадратов невязок",
        title="Сходимость метода Гаусса—Ньютона на функции Розенброка",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_rosenbrock_gauss_newton_convergence.png")

    lm_values = np.maximum([rosen.f(p) for p in tr_lm], 1e-16)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(len(lm_values)), lm_values, label="Левенберг—Марквардт")
    ax.set_yscale("log")
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма квадратов невязок",
        title="Сходимость метода Левенберга—Марквардта на функции Розенброка",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_rosenbrock_lm_convergence.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        np.arange(len(hist_gn_r)), np.maximum(hist_gn_r, 1e-16), label="Гаусс—Ньютон"
    )
    ax.plot(
        np.arange(len(tr_lm)),
        np.maximum([rosen.f(p) for p in tr_lm], 1e-16),
        label="Левенберг—Марквардт",
    )
    ax.set_yscale("log")
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма квадратов невязок",
        title="Сравнение сходимости GN и LM на функции Розенброка",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    save_figure(fig, "task4_rosenbrock_gn_lm_convergence.png")
    print_table(
        ["Метод", "x*", "y*", "SSE"],
        [
            ["Градиентный спуск", f"{p_gd[0]:.5f}", f"{p_gd[1]:.5f}", f"{v_gd:.3e}"],
            ["Гаусс—Ньютон", f"{p_gn[0]:.5f}", f"{p_gn[1]:.5f}", f"{v_gn:.3e}"],
            ["Левенберг—Марквардт", f"{p_lm[0]:.5f}", f"{p_lm[1]:.5f}", f"{v_lm:.3e}"],
        ],
        "Методы МНК на функции Розенброка",
    )
