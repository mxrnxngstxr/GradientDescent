"""Задача Якова: оптимальное распределение времени подготовки."""

import time
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from realization.functions import FloatArray, TargetFunction
from realization.methods import BFGS, FGD, OptimizationResult
from realization.plots import print_table, save_figure
from realization.steps import FixLambda


class ExamProblem(TargetFunction):
    """Задача распределения времени на экзамены."""

    def __init__(
        self,
        time_budget: float = 10.0,
        exam_types: Sequence[str] | None = None,
        parameter_a: Sequence[float] | None = None,
        parameter_b: Sequence[float] | None = None,
        use_penalty: bool = False,
    ) -> None:
        """Создаёт задачу с бюджетом времени и параметрами экзаменов."""
        self.time_budget = time_budget
        self.exam_types = exam_types
        self.parameter_a = parameter_a
        self.parameter_b = parameter_b
        self.num_exams = len(self.exam_types)
        self.use_penalty = use_penalty

    def project(self, theta: ArrayLike) -> FloatArray:
        """Проекция на допустимое множество задачи об экзаменах."""
        theta = np.array(theta, dtype=float)

        theta = np.maximum(theta, 0)

        if np.sum(theta) <= self.time_budget:
            return theta

        theta = self._project_l1_ball(theta, self.time_budget)

        return theta

    def _project_l1_ball(self, theta: ArrayLike, R: float) -> FloatArray:
        """Проекция на L1-шар по формуле из методички."""
        u = np.sort(np.abs(theta))[::-1]
        n = len(u)

        # Вычисление накопительной суммы Σ|θᵢ| - R для поиска порога τ
        cssv = np.cumsum(u) - R
        rho = np.nonzero(u * np.arange(1, n + 1) > cssv)[0]

        if len(rho) == 0:
            return np.zeros_like(theta)

        k = rho[-1] + 1
        tau = cssv[k - 1] / k

        sign_theta = np.sign(theta)
        theta_proj = sign_theta * np.maximum(np.abs(theta) - tau, 0)

        return theta_proj

    def _probability(
        self, study_time: float, exam_type: str, parameter_a: float, parameter_b: float
    ) -> float:
        """Вероятность сдачи экзамена."""
        if exam_type == "sigmoid":
            arg = -parameter_a * (study_time - parameter_b)
            arg = np.clip(arg, -500, 500)
            return 1.0 / (1.0 + np.exp(arg))
        else:
            arg = -((study_time - parameter_a) ** 2) / parameter_b
            arg = np.clip(arg, -500, 0)
            return np.exp(arg)

    def _probability_derivative(
        self, study_time: float, exam_type: str, parameter_a: float, parameter_b: float
    ) -> float:
        """Первая производная вероятности по t."""
        if exam_type == "sigmoid":
            probability = self._probability(
                study_time, exam_type, parameter_a, parameter_b
            )
            return parameter_a * probability * (1 - probability)
        else:
            probability = self._probability(
                study_time, exam_type, parameter_a, parameter_b
            )
            return probability * (-2 * (study_time - parameter_a) / parameter_b)

    def _penalty(self, t: ArrayLike) -> float:
        """h = Σ max²(0,-study_time) + max²(0, Σstudy_time - M)"""
        h = 0.0
        for i in range(self.num_exams):
            if t[i] < 0:
                h += t[i] ** 2
        s = np.sum(t) - self.time_budget
        if s > 0:
            h += s**2
        return h

    def _penalty_grad(self, t: ArrayLike) -> FloatArray:
        """Градиент штрафной функции."""
        grad = np.zeros(self.num_exams)
        for i in range(self.num_exams):
            if t[i] < 0:
                grad[i] += -2 * t[i]
        s = np.sum(t) - self.time_budget
        if s > 0:
            for i in range(self.num_exams):
                grad[i] += 2 * s
        return grad

    def f(self, theta: ArrayLike) -> float:
        """Возвращает отрицательную сумму вероятностей сдачи."""
        probability_sum = 0.0
        for i in range(self.num_exams):
            probability_sum += self._probability(
                theta[i], self.exam_types[i], self.parameter_a[i], self.parameter_b[i]
            )

        f_val = -probability_sum

        if self.use_penalty:
            f_val += self._penalty(theta)

        return f_val

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический градиент."""
        grad = np.zeros(self.num_exams)

        for i in range(self.num_exams):
            grad[i] -= self._probability_derivative(
                theta[i], self.exam_types[i], self.parameter_a[i], self.parameter_b[i]
            )

        if self.use_penalty:
            grad += self._penalty_grad(theta)

        return grad

    def total_probability(self, theta: ArrayLike) -> float:
        """Суммарная вероятность."""
        total = 0.0
        for i in range(self.num_exams):
            total += self._probability(
                theta[i], self.exam_types[i], self.parameter_a[i], self.parameter_b[i]
            )
        return total


class FGDWithProjection(FGD):
    """FGD с проекцией на допустимое множество."""

    def optimize(
        self, f: TargetFunction, theta_0: ArrayLike, gradient_method: str
    ) -> OptimizationResult:
        """Выполняет градиентный спуск с проекцией после каждого шага."""
        theta = np.asarray(theta_0, dtype=float).copy()
        trajectory = [theta.copy()]

        for i in range(self.max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)

            if np.linalg.norm(g) < self.epsilon:
                break

            step_size = self.step_method.step_length(f, theta, g)
            next_theta = theta - step_size * g

            # Проекция на допустимое множество
            if hasattr(f, "project"):
                next_theta = f.project(next_theta)

            trajectory.append(next_theta.copy())
            theta = next_theta

        return theta, float(f.f(theta)), trajectory


def run_jacov_task() -> None:
    """Задание 5: распределение времени подготовки к экзаменам."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 5. РАСПРЕДЕЛЕНИЕ ВРЕМЕНИ ПОДГОТОВКИ")
    print("=" * 72)

    # Параметры вероятностей и общий бюджет времени — как в демонстрационном решении.
    n_subjects = 3
    exam_types = ["sigmoid", "gauss", "sigmoid"]
    parameter_a = [5.0, 4.0, 6.0]
    parameter_b = [1.0, 2.0, 1.5]
    total_time = 10.0
    problem = ExamProblem(
        time_budget=total_time,
        exam_types=exam_types,
        parameter_a=parameter_a,
        parameter_b=parameter_b,
        use_penalty=False,
    )
    start = np.array([total_time / n_subjects] * n_subjects, dtype=float)

    # Проекционный градиентный спуск гарантирует study_time >= 0 и sum(study_time) <= M.
    optimizer = FGDWithProjection(FixLambda(0.03), epsilon=1e-8, max_iterations=10000)
    theta, f_value, trajectory = optimizer.optimize(
        problem, start, gradient_method="analit"
    )
    theta = problem.project(theta)

    print("Время подготовки по предметам:", np.array2string(theta, precision=6))
    print(f"Суммарное время: {np.sum(theta):.6f} из {total_time:.2f}")
    print(
        f"Суммарная вероятность (целевая сумма): {problem.total_probability(theta):.8f}"
    )
    print(f"Значение минимизируемой функции: {problem.f(theta):.8f}")
    print_table(
        ["Экзамен", "Время", "Вероятность сдачи"],
        [
            [
                f"Экзамен {i + 1}",
                f"{theta[i]:.5f}",
                f"{problem._probability(theta[i], exam_types[i], parameter_a[i], parameter_b[i]):.6f}",
            ]
            for i in range(n_subjects)
        ],
        "Распределение времени подготовки",
    )

    # Мультизапуск: сравнение BFGS со штрафом и градиентного спуска
    # с проекцией на допустимое множество (100 независимых стартов).
    rng = np.random.default_rng(42)
    multistart_rows = []
    for run_id in range(1, 101):
        start_run = problem.project(rng.uniform(0.0, total_time, size=n_subjects))

        penalty_problem = ExamProblem(
            time_budget=total_time,
            exam_types=exam_types,
            parameter_a=parameter_a,
            parameter_b=parameter_b,
            use_penalty=True,
        )
        bfgs = BFGS(FixLambda(0.001), epsilon=1e-6, max_iterations=250)
        t0 = time.perf_counter()
        p_bfgs, v_bfgs, tr_bfgs = bfgs.optimize(
            penalty_problem, start_run.copy(), 250, gradient_method="analit"
        )
        time_bfgs = time.perf_counter() - t0
        p_bfgs = problem.project(p_bfgs)

        projected_optimizer = FGDWithProjection(
            FixLambda(0.03), epsilon=1e-7, max_iterations=2500
        )
        t0 = time.perf_counter()
        p_proj, _v_proj, tr_proj = projected_optimizer.optimize(
            problem, start_run.copy(), gradient_method="analit"
        )
        time_proj = time.perf_counter() - t0
        multistart_rows.append(
            [
                run_id,
                f"{problem.total_probability(p_bfgs):.8f}",
                f"{time_bfgs:.5f}",
                f"{problem.total_probability(p_proj):.8f}",
                f"{time_proj:.5f}",
            ]
        )

    print_table(
        ["Запуск", "BFGS: сумма P", "BFGS, с", "FGD+проекция: сумма P", "FGD, с"],
        multistart_rows,
        "Мультизапуск: 100 начальных точек",
    )

    probabilities = [
        problem._probability(theta[i], exam_types[i], parameter_a[i], parameter_b[i])
        for i in range(n_subjects)
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"Экзамен {i + 1}" for i in range(n_subjects)]
    bars = ax.bar(labels, theta)
    ax.set_ylabel("Время подготовки")
    ax.set_title("Оптимальное распределение времени")
    ax.grid(axis="y", alpha=0.25)
    for bar, p in zip(bars, probabilities):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"P={p:.3f}",
            ha="center",
            va="bottom",
        )
    save_figure(fig, "task5_time_allocation.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    vals = [problem.total_probability(p) for p in trajectory]
    ax.plot(np.arange(len(vals)), vals, lw=1.8)
    ax.set(
        xlabel="Итерация",
        ylabel="Сумма вероятностей",
        title="Изменение целевой функции при проекционном спуске",
    )
    ax.grid(alpha=0.25)
    save_figure(fig, "task5_optimization_history.png")
