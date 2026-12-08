"""Экспериментальная часть: fourth task ."""
import numpy as np
import matplotlib.pyplot as plt
from realization.config import RANDOM_SEED
from realization.functions import targetFunction
from realization.steps import FixLambda
from realization.methods import GaussNewton, LevenbergMarquardt
from realization.functions import ExponentialFit
from realization.plots import _save_figure, print_table

def run_fourth_task():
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
    gn = GaussNewton(FixLambda(1.0), eps=1e-9, limIter=100)
    theta_gn, f_gn, traj_gn, hist_gn = gn.optimize(problem, start.copy())

    lm = LevenbergMarquardt(lambda_init=0.01, eps=1e-9, limIter=150)
    theta_lm, f_lm, traj_lm = lm.optimize(problem, start.copy())

    print("Истинные параметры:", (a_true, b_true, c_true))
    print(f"Гаусс—Ньютон:          {np.array2string(theta_gn, precision=7)}, SSE={f_gn:.7f}")
    print(f"Левенберг—Марквардт:   {np.array2string(theta_lm, precision=7)}, SSE={f_lm:.7f}")
    print_table(["Метод", "a", "b", "c", "SSE"], [["Гаусс—Ньютон", *[f"{v:.6f}" for v in theta_gn], f"{f_gn:.6f}"], ["Левенберг—Марквардт", *[f"{v:.6f}" for v in theta_lm], f"{f_lm:.6f}"]], "Результаты аппроксимации")

    x_plot = np.linspace(x_data.min(), x_data.max(), 300)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x_data, y_data, s=28, label="Экспериментальные данные", zorder=3)
    ax.plot(x_plot, a_true * np.exp(-b_true * x_plot) + c_true,
            "k--", lw=1.8, label="Истинная модель")
    ax.plot(x_plot, problem.model(theta_gn, x_plot), lw=2,
            label=f"Гаусс—Ньютон (SSE={f_gn:.3f})")
    ax.plot(x_plot, problem.model(theta_lm, x_plot), lw=2,
            label=f"Левенберг—Марквардт (SSE={f_lm:.3f})")
    ax.set(xlabel="x", ylabel="y", title="Аппроксимация экспоненциальной зависимости")
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, "task4_exponential_fit.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(len(hist_gn)), np.maximum(hist_gn, 1e-16), label="Гаусс—Ньютон")
    ax.plot(np.arange(len(traj_lm)),
            np.maximum([problem.f(p) for p in traj_lm], 1e-16),
            label="Левенберг—Марквардт")
    ax.set_yscale("log")
    ax.set(xlabel="Итерация", ylabel="Сумма квадратов невязок", title="Сравнение сходимости методов")
    ax.grid(alpha=0.25)
    ax.legend()
    _save_figure(fig, "task4_convergence.png")
