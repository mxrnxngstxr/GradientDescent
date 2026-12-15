"""Алгоритмы оптимизации."""

from abc import ABC, abstractmethod
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from realization.functions import TargetFunction
from realization.steps import LambdaMethod

FloatArray: TypeAlias = NDArray[np.float64]
Trajectory: TypeAlias = list[FloatArray]
OptimizationResult: TypeAlias = tuple[FloatArray, float, Trajectory]


def _initial_state(theta_0: ArrayLike) -> tuple[FloatArray, Trajectory]:
    """Создаёт копию начальной точки и начальную историю траектории."""
    theta = np.asarray(theta_0, dtype=float).copy()
    return theta, [theta.copy()]


def _optimization_result(
    objective: TargetFunction, theta: FloatArray, trajectory: Trajectory
) -> OptimizationResult:
    """Формирует единообразный результат оптимизации."""
    return theta, float(objective.f(theta)), trajectory


class Optimizer(ABC):
    """Абстрактный базовый класс для оптимизаторов на основе градиентного спуска."""

    @abstractmethod
    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск процесса оптимизации целевой функции."""


class FGD(Optimizer):
    """Градиентный спуск (Fixed Gradient Descent)."""

    def __init__(
        self, step_method: LambdaMethod, epsilon: float, max_iterations: int
    ) -> None:
        """Инициализация метода градиентного спуска.

        Args:
            step_method : Стратегия выбора длины шага
            epsilon : Порог нормы градиента для остановки
            max_iterations : Максимальное число итераций
        """

        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self, f: TargetFunction, theta_0: ArrayLike, gradient_method: str
    ) -> OptimizationResult:
        """Запуск градиентного спуска для минимизации целевой функции.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            gradient_method : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)
        for i in range(self.max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)
            if np.linalg.norm(g) < self.epsilon:
                break
            step_size = self.step_method.step_length(f, theta, g)
            next_theta = theta - step_size * g
            trajectory.append(next_theta)
            theta = next_theta
        return _optimization_result(f, theta, trajectory)


class CWGD(Optimizer):
    """Координатный градиентный спуск (Coordinate-Wise Gradient Descent)."""

    def __init__(self, step_method: LambdaMethod, random: bool = True) -> None:
        """Инициализация метода координатного градиентного спуска.

        Args:
            step_method : Стратегия выбора длины шага
            random : Если True — координаты на каждой
                итерации обходятся в случайном порядке
                Если False — в порядке 0, 1, ..., n-1
        """

        self.epsilon = 1e-6
        self.max_iterations = 1000
        self.random = random
        self.step_method = step_method

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Выполняет градиентный спуск с импульсом.

        Args:
            f : Объект целевой функции,
            theta_0 : Начальное приближение
            max_iterations : Максимальное число внешних итераций
            gradient_method : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек

        """
        theta, trajectory = _initial_state(theta_0)
        n = len(theta)

        for iteration in range(max_iterations):
            if self.random:
                indices = np.random.permutation(n)
            else:
                indices = np.arange(n)

            for j in indices:
                grad = f.grad(theta, gradient_method, 1e-6)
                step_size = self.step_method.step_length(f, theta, grad)
                theta[j] = theta[j] - step_size * grad[j]

            trajectory.append(theta.copy())

        return _optimization_result(f, theta, trajectory)


class MomentumGD(Optimizer):
    """Градиентный спуск с экспоненциальным накоплением импульса."""

    def __init__(
        self,
        step_method: LambdaMethod,
        momentum_coefficient: float = 0.95,
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        """Инициализирует метод моментума.

        Args:
            step_method: Стратегия выбора длины шага.
            momentum_coefficient: Коэффициент затухания импульса.
            epsilon: Порог нормы градиента для остановки.
            max_iterations: Максимальное число итераций.
        """
        self.momentum_coefficient = momentum_coefficient
        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск координатного градиентного спуска.

        Args:
            f : Объект целевой функции,
            theta_0 : Начальное приближение
            max_iterations : Максимальное число внешних итераций
            gradient_method : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """
        theta, trajectory = _initial_state(theta_0)
        momentum_buffer = np.zeros_like(theta)
        for i in range(min(max_iterations, self.max_iterations)):
            g = f.grad(theta, gradient_method, 1e-6)
            if np.linalg.norm(g) < self.epsilon:
                break
            momentum_buffer = (
                self.momentum_coefficient * momentum_buffer
                + (1 - self.momentum_coefficient) * g
            )
            step_size = self.step_method.step_length(f, theta, momentum_buffer)
            theta = theta - step_size * momentum_buffer
            trajectory.append(theta.copy())
        return _optimization_result(f, theta, trajectory)


class NesterovGD(Optimizer):
    """Градиентный спуск Нестерова."""

    def __init__(
        self,
        step_method: LambdaMethod,
        momentum_coefficient: float = 0.9,
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        """Инициализация метода градиентного спуска Нестерова.

        Args:
            step_method : Стратегия выбора длины шага
            momentum_coefficient : Коэффициент импульса (momentum)
            epsilon : Порог нормы для критериев остановки
            max_iterations : Максимальное число итераций
        """

        self.momentum_coefficient = momentum_coefficient
        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск градиентного спуска Нестерова.


        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """
        theta, trajectory = _initial_state(theta_0)

        momentum_buffer = np.zeros_like(theta)

        for i in range(max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)

            if np.linalg.norm(g) < self.epsilon:
                break

            step_size = self.step_method.step_length(f, theta, -g)
            theta_lookahead = (
                theta - step_size * self.momentum_coefficient * momentum_buffer
            )
            g_lookahead = f.grad(theta_lookahead, gradient_method, 1e-6)
            momentum_buffer = self.momentum_coefficient * momentum_buffer + g_lookahead
            theta = theta - step_size * momentum_buffer
            trajectory.append(theta.copy())

            if np.linalg.norm(step_size * momentum_buffer) < self.epsilon:
                break

        return _optimization_result(f, theta, trajectory)


class AdaGrad(Optimizer):
    """Адаптивный градиентный спуск (AdaGrad)."""

    def __init__(
        self,
        step_method: LambdaMethod,
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        """Инициализация метода адаптивного градиентного спуска.

        Args:
            step_method : Стратегия выбора длины шага
            epsilon : Малая добавка для устойчивости деления
            max_iterations : Максимальное число итераций
        """
        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск метода адаптивного градиентного спуска.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)
        accumulated_squared_gradient = np.zeros_like(theta)
        for i in range(max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)
            accumulated_squared_gradient = accumulated_squared_gradient + g**2
            step_size = self.step_method.step_length(f, theta, g)
            adaptive_step = step_size / (
                np.sqrt(accumulated_squared_gradient) + self.epsilon
            )
            theta = theta - adaptive_step * g
            trajectory.append(theta)
        return _optimization_result(f, theta, trajectory)


class RMSprop(Optimizer):
    """Метод RMSprop (Root Mean Square Propagation)."""

    def __init__(
        self,
        step_method: LambdaMethod,
        gamma: float = 0.9,
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        """Инициализация метода RMSprop.

        Args:
            step_method : Стратегия выбора длины шага
            gamma : Коэффициент затухания для скользящего среднего
            epsilon : Малая добавка для устойчивости деления
            max_iterations : Максимальное число итераций
        """

        super().__init__()
        self.step_method = step_method
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск метода RMSprop.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)
        squared_gradient_average = np.zeros_like(theta)
        for i in range(max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)
            squared_gradient_average = (
                self.gamma * squared_gradient_average + (1 - self.gamma) * g**2
            )
            step_size = self.step_method.step_length(f, theta, g)
            adaptive_step = step_size / (
                np.sqrt(squared_gradient_average) + self.epsilon
            )
            theta = theta - adaptive_step * g
            trajectory.append(theta)
        return _optimization_result(f, theta, trajectory)


class Adam(Optimizer):
    """Метод Adam (Adaptive Moment Estimation)."""

    def __init__(
        self,
        step_method: LambdaMethod,
        beta_1: float,
        beta_2: float,
        epsilon: float = 1e-6,
        max_iterations: int = 1000,
    ) -> None:
        """Инициализация метода Adam.

        Args:
            step_method : Стратегия выбора длины шага
            beta_1 : Коэффициент затухания для первого момента
            beta_2 : Коэффициент затухания для второго момента
            epsilon : Малая добавка для устойчивости деления
            max_iterations : Максимальное число итераций
        """

        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.beta_1 = beta_1
        self.beta_2 = beta_2

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str,
    ) -> OptimizationResult:
        """Запуск метода Adam.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)
        m = np.zeros_like(theta)
        momentum_buffer = np.zeros_like(theta)
        for i in range(1, max_iterations + 1):
            g = f.grad(theta, gradient_method, 1e-6)
            m = self.beta_1 * m + (1 - self.beta_1) * g
            momentum_buffer = self.beta_2 * momentum_buffer + (1 - self.beta_2) * g**2
            m_hat = m / (1 - self.beta_1**i)
            second_moment_corrected = momentum_buffer / (1 - self.beta_2**i)
            step_size = self.step_method.step_length(f, theta, g)
            theta = theta - step_size * m_hat / (
                np.sqrt(second_moment_corrected) + self.epsilon
            )
            trajectory.append(theta)
        return _optimization_result(f, theta, trajectory)


class NelderMead(Optimizer):
    """Метод Нелдера–Мида (симплекс-метод)."""

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 2.0,
        sigma: float = 0.5,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        """Инициализация метода Нелдера–Мида.

        Args:
            alpha : Коэффициент отражения
            beta : Коэффициент сжатия
            gamma : Коэффициент расширения
            sigma : Коэффициент сжатия симплекса к лучшей точке
            epsilon : Порог для критерия остановки
            max_iterations : Максимальное число итераций
        """
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.sigma = sigma

    def __make_simplex(self, theta_0: ArrayLike) -> list[FloatArray]:
        """Построение начального симплекса по начальной точке.

        Args:
            theta_0 : Начальная точка (центр симплекса)
        Return:
            simplex : Список из n+1 вершин симплекса в n-мерном пространстве
        """

        theta_0 = np.array(theta_0)
        n = len(theta_0)
        simplex = [theta_0]
        for i in range(n):
            point = theta_0.copy()
            if theta_0[i] != 0:
                h = 0.05
            else:
                h = 0.00025
            point[i] += h
            simplex.append(point)
        return simplex

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str | None = None,
    ) -> OptimizationResult:
        """Запуск метода Нелдера–Мида.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Не используется (метод безградиентный)
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история лучших точек симплекса на каждой итерации
        """

        simplex = self.__make_simplex(theta_0)
        trajectory = [np.array(simplex[0])]
        for i in range(max_iterations):
            values = np.array([f.f(p) for p in simplex])
            sorted_idx = np.argsort(values)

            # Критерий остановки: малый размер симплекса и разброс значений f.
            best_idx_now = sorted_idx[0]
            simplex_size = np.max(
                np.linalg.norm(np.asarray(simplex) - simplex[best_idx_now], axis=1)
            )
            if simplex_size < self.epsilon and np.ptp(values) < self.epsilon:
                break

            best_index = sorted_idx[0]
            second_worst_index = sorted_idx[-2]
            worst_index = sorted_idx[-1]

            best_point = simplex[best_index]
            worst_point = simplex[worst_index]

            best_value = values[best_index]
            second_worst_value = values[second_worst_index]
            worst_value = values[worst_index]

            points = []

            for j in range(len(simplex)):
                if j != worst_index:
                    points.append(simplex[j])
            centroid = np.mean(points, axis=0)
            reflected_point = centroid + self.alpha * (centroid - worst_point)
            reflected_value = f.f(reflected_point)

            if best_value <= reflected_value < second_worst_value:
                simplex[worst_index] = reflected_point
                trajectory.append(np.array(simplex[best_index]))
                continue

            if reflected_value < best_value:
                expanded_point = centroid + self.gamma * (reflected_point - centroid)
                expanded_value = f.f(expanded_point)
                if expanded_value < reflected_value:
                    simplex[worst_index] = expanded_point
                else:
                    simplex[worst_index] = reflected_point
                trajectory.append(np.array(simplex[best_index]))
                continue
            contracted_point = centroid + self.beta * (worst_point - centroid)
            contracted_value = f.f(contracted_point)

            if contracted_value < worst_value:
                simplex[worst_index] = contracted_point
                trajectory.append(np.array(simplex[best_index]))
                continue

            for j in range(len(simplex)):
                if j != best_index:
                    simplex[j] = best_point + self.sigma * (simplex[j] - best_point)
            trajectory.append(np.array(simplex[best_index]))
        values = np.array([f.f(p) for p in simplex])
        best_idx = np.argmin(values)
        best = simplex[best_idx]
        return _optimization_result(f, best, trajectory)


class Newton(Optimizer):
    """Метод Ньютона (второго порядка)."""

    def __init__(
        self,
        epsilon: float = 1e-6,
        max_iterations: int | None = None,
        hessian_method: str = "analit",
    ) -> None:
        """Инициализация метода Ньютона.

        Args:
            epsilon : Порог нормы для критериев остановки
            max_iterations : Максимальное число итераций
            hessian_method : Способ вычисления Гессиана
        """

        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.hessian_method = hessian_method
        self.h = 1e-5

    def _hessian_numerical(self, f: TargetFunction, theta: ArrayLike) -> FloatArray:
        """Численное вычисление Гессиана методом конечных разностей.

        Args:
            f : Объект целевой функции
            theta : Точка, в которой вычисляется Гессиан
        Return:
            H : Симметричная матрица Гессиана размера (n, n)
        """

        n = len(theta)
        hessian = np.zeros((n, n))
        h = self.h
        f0 = f.f(theta)
        for i in range(n):
            for j in range(i, n):
                ei = np.zeros(n)
                ei[i] = h
                ej = np.zeros(n)
                ej[j] = h
                f_ij = f.f(theta + ei + ej)
                f_i = f.f(theta + ei)
                f_j = f.f(theta + ej)
                hessian[i, j] = (f_ij - f_i - f_j + f0) / (h * h)
                hessian[j, i] = hessian[i, j]
        return hessian

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int,
        gradient_method: str | None = None,
    ) -> OptimizationResult:
        """Запуск метода Ньютона.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)
        for i in range(max_iterations):
            g = f.grad(theta, gradient_method, 1e-6)

            if np.linalg.norm(g) < self.epsilon:
                break

            if self.hessian_method == "analit":
                hessian = f.hessian_analytic(theta)
            else:
                hessian = self._hessian_numerical(f, theta)

            try:
                delta = np.linalg.solve(hessian, -g)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(hessian, -g, rcond=None)[0]

            if np.dot(g, delta) > 0:
                delta = -delta

            step_norm = np.linalg.norm(delta)
            if step_norm > 20.0:
                delta = delta / step_norm * 10.0

            theta = theta + delta
            trajectory.append(theta.copy())
            if np.linalg.norm(delta) < self.epsilon:
                break
        return _optimization_result(f, theta, trajectory)


class BFGS(Optimizer):
    """Квазиньютоновский метод BFGS."""

    def __init__(
        self,
        step_method: LambdaMethod,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        """Инициализация метода BFGS.

        Args:
            step_method : Стратегия выбора длины шага
            epsilon : Порог нормы градиента для критерия остановки
            max_iterations : Максимальное число итераций
        """

        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.step_method = step_method

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int = 1000,
        gradient_method: str | None = None,
    ) -> OptimizationResult:
        """Запуск метода BFGS.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            max_iterations : Максимальное число итераций
            gradient_method : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        n = len(theta_0)
        theta, trajectory = _initial_state(theta_0)
        inverse_hessian = np.eye(n)
        g = f.grad(theta, gradient_method, 1e-6)
        for i in range(max_iterations):
            if np.linalg.norm(g) < self.epsilon:
                break

            d_k = -inverse_hessian @ g

            if np.dot(g, d_k) >= 0:
                inverse_hessian = np.eye(n)
                d_k = -g

            step_size = self.step_method.step_length(f, theta, -d_k)
            s_k = step_size * d_k
            theta_new = theta + s_k
            g_new = f.grad(theta_new, gradient_method, 1e-6)
            y_k = g_new - g
            sy = np.dot(s_k, y_k)
            if sy > 1e-10:
                hessian_times_y = inverse_hessian @ y_k
                curvature_term = np.dot(y_k, hessian_times_y)
                # перемножение вектор-столбеца на вектор-строку,
                # создавая матрицу s_k * s_k^T
                term1 = np.outer(s_k, s_k) / sy
                term2 = np.outer(hessian_times_y, hessian_times_y) / curvature_term
                inverse_hessian = inverse_hessian + term1 - term2
            theta = theta_new
            g = g_new
            trajectory.append(theta.copy())
        return _optimization_result(f, theta, trajectory)


class GradientDescent(Optimizer):
    """Метод градиентного спуска для задач наименьших квадратов."""

    def __init__(
        self,
        step_method: LambdaMethod,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        """Инициализация метода градиентного спуска.

        Args:
            step_method : Стратегия выбора длины шага
            epsilon : Порог нормы градиента для критерия остановки
            max_iterations : Максимальное число итераций
        """

        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self, f: TargetFunction, theta_0: ArrayLike
    ) -> tuple[FloatArray, float, FloatArray, FloatArray]:
        """Запуск метода градиентного спуска.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
            chi2_history : история значений функции на каждой итерации
        """

        theta, trajectory = _initial_state(theta_0)
        chi2_history = [f.f(theta)]

        for i in range(self.max_iterations):
            jacobian_matrix = f.jacobian(theta)
            r = f.residuals(theta)

            g = 2 * jacobian_matrix.T @ r

            h_gd = -g

            norm_h = np.linalg.norm(h_gd)
            if norm_h > 0:
                h_gd = h_gd / norm_h

            max_step = 0.1
            lam = min(self.step_method.step_length(f, theta, h_gd), max_step)

            theta = theta + lam * h_gd

            trajectory.append(theta.copy())
            chi2_history.append(f.f(theta))

            if np.linalg.norm(g) < self.epsilon:
                break

        return theta, f.f(theta), np.array(trajectory), np.array(chi2_history)


class GaussNewton(Optimizer):
    """Метод Гаусса–Ньютона для задач наименьших квадратов."""

    def __init__(
        self,
        step_method: LambdaMethod,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        """Инициализация метода Гаусса–Ньютона.

        Args:
            step_method : Стратегия выбора длины шага
            epsilon : Порог нормы шага для критерия остановки
            max_iterations : Максимальное число итераций
        """

        self.step_method = step_method
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self, f: TargetFunction, theta_0: ArrayLike
    ) -> tuple[FloatArray, float, FloatArray, FloatArray]:
        """Запуск метода Гаусса–Ньютона.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
            chi2_history : история значений функции на каждой итерации
        """

        theta, trajectory = _initial_state(theta_0)
        chi2_history = [f.f(theta)]

        for i in range(self.max_iterations):
            jacobian_matrix = f.jacobian(theta)
            r = f.residuals(theta)

            hessian = jacobian_matrix.T @ jacobian_matrix
            g = jacobian_matrix.T @ r

            regularized_hessian = hessian + 1e-8 * np.eye(len(theta))
            h_gn = np.linalg.solve(regularized_hessian, g)

            lam = self.step_method.step_length(f, theta, -h_gn)

            theta = theta - lam * h_gn

            trajectory.append(theta.copy())
            chi2_history.append(f.f(theta))

            if np.linalg.norm(h_gn) < self.epsilon:
                break

        return theta, f.f(theta), np.array(trajectory), np.array(chi2_history)


class LevenbergMarquardt(Optimizer):
    """Метод Левенберга-Марквардта"""

    def __init__(
        self,
        lambda_init: float = 0.01,
        lambda_down: float = 3.0,
        lambda_up: float = 2.0,
        rho_threshold: float = 0.25,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
    ) -> None:
        """Инициализация метода Левенберга–Марквардта.

        Args:
            lambda_init : Начальное значение параметра регуляризации
            lambda_down : Коэффициент уменьшения lambda при успешном шаге
            lambda_up : Коэффициент увеличения lambda при неудачном шаге
            rho_threshold : Порог отношения фактического/предсказанного убывания
            epsilon : Порог для критериев остановки
            max_iterations : Максимальное число итераций
        """

        super().__init__()
        self.lambda_init = lambda_init
        self.lambda_down = lambda_down
        self.lambda_up = lambda_up
        self.rho_threshold = rho_threshold
        self.epsilon = epsilon
        self.max_iterations = max_iterations

    def optimize(
        self, f: TargetFunction, theta_0: ArrayLike
    ) -> tuple[FloatArray, float, FloatArray, FloatArray]:
        """Запуск метода Левенберга–Марквардта.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
        Return:
            theta : найденная точка минимума
            objective_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta, trajectory = _initial_state(theta_0)

        lambda_param = self.lambda_init
        objective_value = f.f(theta)

        for i in range(self.max_iterations):
            jacobian_matrix = f.jacobian(theta)
            r = f.residuals(theta)

            jacobian_t_jacobian = jacobian_matrix.T @ jacobian_matrix
            jacobian_t_residuals = jacobian_matrix.T @ r

            # Диагональ для регуляризации
            jacobian_diagonal = np.diag(jacobian_t_jacobian).copy()
            jacobian_diagonal[jacobian_diagonal == 0] = 1e-10

            lm_hessian = jacobian_t_jacobian + lambda_param * np.diag(jacobian_diagonal)

            try:
                h_lm = np.linalg.solve(lm_hessian, -jacobian_t_residuals)
            except np.linalg.LinAlgError:
                lambda_param *= self.lambda_up
                continue

            theta_new = theta + h_lm
            new_objective_value = f.f(theta_new)

            actual_reduction = objective_value - new_objective_value

            predicted_reduction = np.abs(
                np.dot(
                    h_lm,
                    lambda_param * np.diag(jacobian_diagonal) @ h_lm
                    + jacobian_t_residuals,
                )
            )

            if predicted_reduction > 1e-12:
                rho = actual_reduction / predicted_reduction
            else:
                rho = 0.0

            if rho > self.rho_threshold:
                theta = theta_new
                objective_value = new_objective_value
                lambda_param = max(lambda_param / self.lambda_down, 1e-9)
            else:
                lambda_param = min(lambda_param * self.lambda_up, 1e7)

            trajectory.append(theta.copy())

            if np.linalg.norm(h_lm) < self.epsilon:
                break
            if objective_value < self.epsilon:
                break

        return theta, objective_value, trajectory


class PSO(Optimizer):
    """Метод роя частиц.

    Коэффициенты обучения c1, c2 и коэффициент
    инерции ω не являются константами, а зависят от частицы:

        c1_k = exp(F_GB) / (exp(F_GB) + exp(F_k^LB))
        c2_k = exp(F_k^LB) / (exp(F_GB) + exp(F_k^LB))

               ⎧ ξ                          , F_k <= F_GB и F_k <= F_k^LB
        ω_k =  ⎨ (F_k - F_GB)^γ             , F_GB < F_k < F_k^LB
               ⎩ (2F_k - F_GB - F_k^LB)^γ   , F_GB < F_k и F_k^LB < F_k

    Обновление частицы:

        D_new = ω_k * D_old + c1_k * r1 * (X_k^LB - X_k) + c2_k * r2 * (X_GB - X_k)
        X_new = X_k + D_new

    Критерий остановки: |F_k^LB - F_GB| < ε для всех частиц.
    """

    def __init__(
        self,
        n_particles: int = 20,
        xi: float = 0.01,
        gamma: float = 2.0,
        u_max: float = 0.5,
        epsilon: float = 1e-6,
        max_iterations: int = 100,
        omega_max: float = 0.99,
    ) -> None:
        """Инициализация метода роя частиц.

        Args:
            n_particles : Количество частиц в рое
            xi : Коэффициент инерции ξ для частицы, обновившей глобальный минимум
            gamma : Показатель степени γ в адаптивном коэффициенте инерции
            u_max : Максимальная по модулю начальная скорость частиц
            epsilon : Порог ε критерия остановки |F_k^LB - F_GB| < ε
            max_iterations : Максимальное число итераций
            omega_max : Верхняя граница ω (защита от расходимости, когда
                значения функции велики и (F_k - F_GB)^γ становится огромным)
        """

        super().__init__()
        self.n_particles = n_particles
        self.xi = xi
        self.gamma = gamma
        self.u_max = u_max
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.omega_max = omega_max

    @staticmethod
    def _learning_factors(
        f_global: float, f_local: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Коэффициенты c1_k, c2_k по формуле (7) статьи.

        Это softmax от пары (F_GB, F_k^LB); вычисляется в устойчивой форме,
        чтобы exp не переполнялся при больших значениях функции.
        """
        shift = np.maximum(f_global, f_local)
        exp_global = np.exp(f_global - shift)
        exp_local = np.exp(f_local - shift)
        total = exp_global + exp_local
        return exp_global / total, exp_local / total

    def _inertia(
        self, f_now: FloatArray, f_global: float, f_local: FloatArray
    ) -> FloatArray:
        """Коэффициент инерции ω_k по формуле (8) статьи.

        f_global и f_local здесь - лучшие значения, известные ДО учёта
        текущего значения F_k, иначе второй случай (F_k лучше личного
        рекорда, но не лучше глобального) был бы недостижим.
        """
        improved_global = (f_now <= f_global) & (f_now <= f_local)
        improved_local = (f_global < f_now) & (f_now < f_local)
        # Разность неотрицательна во всех ветках, где она используется.
        diff_local = np.maximum(f_now - f_global, 0.0)
        diff_worse = np.maximum(2.0 * f_now - f_global - f_local, 0.0)
        with np.errstate(over="ignore"):
            omega = np.where(
                improved_global,
                self.xi,
                np.where(
                    improved_local,
                    diff_local**self.gamma,
                    diff_worse**self.gamma,
                ),
            )
        return np.minimum(omega, self.omega_max)

    def optimize(
        self,
        f: TargetFunction,
        theta_0: ArrayLike,
        max_iterations: int = 1000,
        bounds: list[tuple[float, float]] | None = None,
        gradient_method: str | None = None,
    ) -> tuple[FloatArray, float, dict[str, list[Any]]]:
        """Запуск метода роя частиц.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение (одна из частиц стартует отсюда)
            max_iterations : Максимальное число итераций
            bounds : Границы поиска по каждой координате
            gradient_method : Не используется
        Return:
            X_GB : лучшая найденная точка
            F_GB : значение функции в лучшей точке
            history : словарь с историей (positions, velocities, X_GB, F_GB)
        """

        theta_0 = np.asarray(theta_0, dtype=float)
        n = len(theta_0)
        count = self.n_particles

        if bounds is None:
            bounds = [(theta_0[i] - 2.0, theta_0[i] + 2.0) for i in range(n)]
        low = np.array([b[0] for b in bounds], dtype=float)
        high = np.array([b[1] for b in bounds], dtype=float)

        # (i) случайная инициализация частиц; нулевая частица - заданная точка
        positions = np.random.uniform(low, high, size=(count, n))
        positions[0] = np.clip(theta_0, low, high)
        # D_old на первой итерации задаётся случайно
        displacement = np.random.uniform(-self.u_max, self.u_max, size=(count, n))

        history: dict[str, list[Any]] = {
            "positions": [],
            "velocities": [],
            "X_GB": [],
            "F_GB": [],
        }

        # (ii) значения функции и (iii) локальные/глобальные лучшие
        values = np.array([f.f(x) for x in positions], dtype=float)
        local_best_values = values.copy()
        local_best_positions = positions.copy()
        best = int(np.argmin(values))
        global_best_value = float(values[best])
        global_best_position = positions[best].copy()
        # лучшие значения «прошлой итерации» для выбора ω; на первой итерации
        # прошлого нет, поэтому используются начальные лучшие значения
        prev_local = local_best_values.copy()
        prev_global = global_best_value

        for iteration in range(max_iterations):
            if iteration > 0:
                values = np.array([f.f(x) for x in positions], dtype=float)
                prev_local = local_best_values.copy()
                prev_global = global_best_value

                better = values < local_best_values
                local_best_values[better] = values[better]
                local_best_positions[better] = positions[better]

                best = int(np.argmin(values))
                if values[best] < global_best_value:
                    global_best_value = float(values[best])
                    global_best_position = positions[best].copy()

            history["positions"].append(positions.copy())
            history["velocities"].append(displacement.copy())
            history["X_GB"].append(global_best_position.copy())
            history["F_GB"].append(global_best_value)

            # (iv) критерий остановки: |F_k^LB - F_GB| < ε для любой частицы
            if np.all(np.abs(local_best_values - global_best_value) < self.epsilon):
                break

            omega = self._inertia(values, prev_global, prev_local)
            c1, c2 = self._learning_factors(global_best_value, local_best_values)

            r1 = np.random.random((count, n))
            r2 = np.random.random((count, n))
            displacement = (
                omega[:, None] * displacement
                + c1[:, None] * r1 * (local_best_positions - positions)
                + c2[:, None] * r2 * (global_best_position - positions)
            )
            new_positions = np.clip(positions + displacement, low, high)
            # D_old - фактическое смещение (с учётом отсечения по границам)
            displacement = new_positions - positions
            positions = new_positions

        return global_best_position, global_best_value, history
