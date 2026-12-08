"""Задача Якова: оптимальное распределение времени подготовки."""
import numpy as np
import matplotlib.pyplot as plt
from realization.functions import targetFunction
from realization.steps import FixLambda
from realization.methods import FGD
from realization.plots import save_figure, print_table
class ExamProblem(targetFunction):
    """Задача распределения времени на экзамены."""

    def __init__(self, M=10, types=None, a=None, b=None, use_penalty=False):
        self.M = M
        self.types = types
        self.a = a
        self.b = b
        self.N = len(self.types)
        self.use_penalty = use_penalty

    def project(self, theta):
        """Проекция на допустимое множество задачи об экзаменах."""
        theta = np.array(theta, dtype=float)

        theta = np.maximum(theta, 0)

        if np.sum(theta) <= self.M:
            return theta

        theta = self._project_l1_ball(theta, self.M)

        return theta

    def _project_l1_ball(self, theta, R):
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

    def _P(self, t_i, exam_type, a, b):
        """Вероятность сдачи экзамена."""
        if exam_type == "sigmoid":
            arg = -a * (t_i - b)
            arg = np.clip(arg, -500, 500)
            return 1.0 / (1.0 + np.exp(arg))
        else:
            arg = -((t_i - a) ** 2) / b
            arg = np.clip(arg, -500, 0)
            return np.exp(arg)

    def _dP_dt(self, t_i, exam_type, a, b):
        """Первая производная вероятности по t."""
        if exam_type == "sigmoid":
            P = self._P(t_i, exam_type, a, b)
            return a * P * (1 - P)
        else:
            P = self._P(t_i, exam_type, a, b)
            return P * (-2 * (t_i - a) / b)

    def _penalty(self, t):
        """h = Σ max²(0,-t_i) + max²(0, Σt_i - M)"""
        h = 0.0
        for i in range(self.N):
            if t[i] < 0:
                h += t[i] ** 2
        s = np.sum(t) - self.M
        if s > 0:
            h += s**2
        return h

    def _penalty_grad(self, t):
        """Градиент штрафной функции."""
        grad = np.zeros(self.N)
        for i in range(self.N):
            if t[i] < 0:
                grad[i] += -2 * t[i]
        s = np.sum(t) - self.M
        if s > 0:
            for i in range(self.N):
                grad[i] += 2 * s
        return grad

    def f(self, theta):

        sum_P = 0.0
        for i in range(self.N):
            sum_P += self._P(theta[i], self.types[i], self.a[i], self.b[i])

        f_val = -sum_P

        if self.use_penalty:
            f_val += self._penalty(theta)

        return f_val

    def GradAnalit(self, theta):
        """Аналитический градиент."""
        grad = np.zeros(self.N)

        for i in range(self.N):
            grad[i] -= self._dP_dt(theta[i], self.types[i], self.a[i], self.b[i])

        if self.use_penalty:
            grad += self._penalty_grad(theta)

        return grad

    def total_probability(self, theta):
        """Суммарная вероятность."""
        total = 0.0
        for i in range(self.N):
            total += self._P(theta[i], self.types[i], self.a[i], self.b[i])
        return total


class FGDWithProjection(FGD):
    """FGD с проекцией на допустимое множество."""

    def optimize(self, f: targetFunction, theta_0, methodGrad):
        theta = theta_0.copy()
        traectoria = [theta.copy()]

        for i in range(self.limIter):
            g = f.grad(theta, methodGrad, 1e-6)

            if np.linalg.norm(g) < self.eps:
                break

            lambdaStep = self.lambdaMethod.stepLambda(f, theta, g)
            thetaNext = theta - lambdaStep * g

            # Проекция на допустимое множество
            if hasattr(f, "project"):
                thetaNext = f.project(thetaNext)

            traectoria.append(thetaNext.copy())
            theta = thetaNext

        return theta, f.f(theta), traectoria# %%


"""Экспериментальная часть: fifth task ."""
import numpy as np
import matplotlib.pyplot as plt
from realization.steps import FixLambda


from realization.plots import save_figure, print_table

def run_jacov_task():
    """Задание 5: распределение времени подготовки к экзаменам."""
    print("\n" + "=" * 72)
    print("ЗАДАНИЕ 5. РАСПРЕДЕЛЕНИЕ ВРЕМЕНИ ПОДГОТОВКИ")
    print("=" * 72)

    # Параметры вероятностей и общий бюджет времени — как в демонстрационном решении.
    n_subjects = 3
    exam_types = ["sigmoid", "gauss", "sigmoid"]
    a = [5.0, 4.0, 6.0]
    b = [1.0, 2.0, 1.5]
    total_time = 10.0
    problem = ExamProblem(M=total_time, types=exam_types, a=a, b=b, use_penalty=False)
    start = np.array([total_time / n_subjects] * n_subjects, dtype=float)

    # Проекционный градиентный спуск гарантирует t_i >= 0 и sum(t_i) <= M.
    optimizer = FGDWithProjection(FixLambda(0.03), eps=1e-8, limIter=10000)
    theta, f_value, trajectory = optimizer.optimize(problem, start, methodGrad="analit")
    theta = problem.project(theta)

    print("Время подготовки по предметам:", np.array2string(theta, precision=6))
    print(f"Суммарное время: {np.sum(theta):.6f} из {total_time:.2f}")
    print(f"Суммарная вероятность (целевая сумма): {problem.total_probability(theta):.8f}")
    print(f"Значение минимизируемой функции: {problem.f(theta):.8f}")
    print_table(["Экзамен", "Время", "Вероятность сдачи"], [[f"Экзамен {i+1}", f"{theta[i]:.5f}", f"{problem._P(theta[i], exam_types[i], a[i], b[i]):.6f}"] for i in range(n_subjects)], "Распределение времени подготовки")

    probabilities = [problem._P(theta[i], exam_types[i], a[i], b[i])
                     for i in range(n_subjects)]
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [f"Экзамен {i+1}" for i in range(n_subjects)]
    bars = ax.bar(labels, theta)
    ax.set_ylabel("Время подготовки")
    ax.set_title("Оптимальное распределение времени")
    ax.grid(axis="y", alpha=0.25)
    for bar, p in zip(bars, probabilities):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"P={p:.3f}", ha="center", va="bottom")
    save_figure(fig, "task5_time_allocation.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    vals = [problem.total_probability(p) for p in trajectory]
    ax.plot(np.arange(len(vals)), vals, lw=1.8)
    ax.set(xlabel="Итерация", ylabel="Сумма вероятностей",
           title="Изменение целевой функции при проекционном спуске")
    ax.grid(alpha=0.25)
    save_figure(fig, "task5_optimization_history.png")
