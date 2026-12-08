"""Целевые функции, их производные и модели для МНК."""

from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
GradientMethod: TypeAlias = Literal["analit", "chisl"]


class TargetFunction:
    """Класс целевой функции для оптимизации."""

    def __init__(self) -> None:
        """Инициализация объекта целевой функции."""

    def f(self, theta: ArrayLike) -> float:
        """Вычисляет значение целевой функции в заданной точке.

        Args:
            theta: Вектор параметров.

        Returns:
            Значение целевой функции.

        Raises:
            NotImplementedError: Если метод не переопределён в подклассе.
        """
        raise NotImplementedError

    def grad(
        self, theta: ArrayLike, gradient_method: GradientMethod, epsilon: float
    ) -> FloatArray:
        """Вычисление градиента целевой функции выбранным методом.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент
            gradient_method : Способ вычисления градиента
            epsilon : Шаг дифференцирования для численного

        Returns:
            Вектор градиента
        """
        if gradient_method == "analit":
            return self.grad_analytic(theta)
        elif gradient_method == "chisl":
            return self.grad_numerical(theta, epsilon)
        raise ValueError(
            f"Неизвестный способ вычисления градиента: {gradient_method!r}"
        )

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Вычисление аналитического градиента целевой функции.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент

        Return:
            Вектор градиента
        """
        raise NotImplementedError

    def grad_numerical(self, theta: ArrayLike, epsilon: float = 1e-7) -> FloatArray:
        """Вычисление численного градиента.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент
            epsilon : Шаг дифференцирования.

        Return:
            Вектор градиента
        """
        x, y = theta
        f0 = self.f(theta)
        df_dx = (self.f(np.array([x + epsilon, y])) - f0) / epsilon
        df_dy = (self.f(np.array([x, y + epsilon])) - f0) / epsilon
        return np.array([df_dx, df_dy])


class Rosenbrock(TargetFunction):
    """Целевая функция Розенброка."""

    def f(self, theta: ArrayLike) -> float:
        """Вычисление значения функции Розенброка в точке theta.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Значение функции
        """

        x, y = theta
        return (1 - x) ** 2 + 100 * (y - x**2) ** 2

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический градиент функции Розенброка.

        Args:
            theta : Вектор параметров [x, y].

        Return:
            Вектор градиента
        """

        x, y = theta
        grad_x = -2 * (1 - x) - 400 * x * (y - x**2)
        grad_y = 200 * (y - x**2)
        return np.array([grad_x, grad_y])

    def hessian_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический Гессиан функции Розенброка.

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Гессиана размера (2, 2) в точке theta
        """
        x, y = theta
        hessian = np.zeros((2, 2))
        hessian[0, 0] = 2 - 400 * (y - 3 * x**2)
        hessian[0, 1] = -400 * x
        hessian[1, 0] = -400 * x
        hessian[1, 1] = 200
        return hessian

    def residuals(self, theta: ArrayLike) -> FloatArray:
        """Вектор невязок r(theta), такой что f(theta) = sum(r_i^2).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Вектор невязок
        """

        x, y = theta
        return np.array([1 - x, 10 * (y - x**2)])

    def jacobian(self, theta: ArrayLike) -> FloatArray:
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби размера (2, 2) в точке theta
        """

        x, _y = theta
        jacobian_matrix = np.array([[-1.0, 0.0], [-20.0 * x, 10.0]])
        return jacobian_matrix


class Himmelblay(TargetFunction):
    """Целевая функция Химмельблау."""

    def f(self, theta: ArrayLike) -> float:
        """Вычисление значения функции Химмельблау в точке theta.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Значение функции
        """
        x, y = theta
        return (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический градиент функции Химмельблау.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Вектор градиента
        """
        x, y = theta
        grad_x = 4 * x * (x**2 + y - 11) + 2 * (x + y**2 - 7)
        grad_y = 2 * (x**2 + y - 11) + 4 * y * (x + y**2 - 7)
        return np.array([grad_x, grad_y])

    def hessian_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический Гессиан функции Химмельблау.

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Гессиана размера (2, 2) в точке theta.
        """
        x, y = theta
        hessian = np.zeros((2, 2))
        hessian[0, 0] = 12 * x**2 + 4 * y - 42
        hessian[0, 1] = 4 * x + 4 * y
        hessian[1, 0] = 4 * x + 4 * y
        hessian[1, 1] = 12 * y**2 + 4 * x - 26
        return hessian

    def residuals(self, theta: ArrayLike) -> FloatArray:
        """Вектор невязок r(theta), такой что f(theta) = sum(r_i^2).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Вектор невязок
        """
        x, y = theta
        return np.array([x**2 + y - 11, x + y**2 - 7])

    def jacobian(self, theta: ArrayLike) -> FloatArray:
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби размера (2, 2) в точке theta
        """
        x, y = theta
        jacobian_matrix = np.array([[2 * x, 1], [1, 2 * y]])
        return jacobian_matrix


class Rastrigin(TargetFunction):
    """Целевая функция Растригина."""

    def f(self, theta: ArrayLike) -> float:
        """Вычисление значения функции Растригина в точке theta.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Значение функции
        """

        x, y = theta
        return (
            20 + x**2 + y**2 - 10 * np.cos(2 * np.pi * x) - 10 * np.cos(2 * np.pi * y)
        )

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический градиент функции Растригина.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Вектор градиента
        """

        x, y = theta
        grad_x = 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)
        grad_y = 2 * y + 20 * np.pi * np.sin(2 * np.pi * y)
        return np.array([grad_x, grad_y])

    def hessian_analytic(self, theta: ArrayLike) -> FloatArray:
        """Аналитический Гессиан функции Растригина.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Диагональная матрица Гессиана размера (2, 2) в точке theta.
        """

        x, y = theta
        hessian = np.zeros((2, 2))
        hessian[0, 0] = 2 + 40 * np.pi**2 * np.cos(2 * np.pi * x)
        hessian[0, 1] = 0
        hessian[1, 0] = 0
        hessian[1, 1] = 2 + 40 * np.pi**2 * np.cos(2 * np.pi * y)
        return hessian

    def residuals(self, theta: ArrayLike) -> FloatArray:
        """Вектор невязок r(theta), такой что f(theta) ≈ sum(r_i²).

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Вектор невязок
        """

        x, y = theta
        return np.array(
            [
                np.sqrt(20),
                x,
                y,
                np.sqrt(20) * np.sin(np.pi * x),
                np.sqrt(20) * np.sin(np.pi * y),
            ]
        )

    def jacobian(self, theta: ArrayLike) -> FloatArray:
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби
        """

        x, y = theta
        jacobian_matrix = np.array(
            [
                [0, 0],
                [1, 0],
                [0, 1],
                [np.sqrt(20) * np.pi * np.cos(np.pi * x), 0],
                [0, np.sqrt(20) * np.pi * np.cos(np.pi * y)],
            ]
        )
        return jacobian_matrix


class RosenbrockND(TargetFunction):
    """N-мерное обобщение функции Розенброка."""

    def __init__(self, n: int = 6) -> None:
        """Инициализация n-мерной функции Розенброка.

        Args:
            n : Размерность пространства параметров
        """

        self.n = n

    def f(self, theta: ArrayLike) -> float:
        """Вычисление значения n-мерной функции Розенброка в точке theta.

        Args:
            theta : Вектор параметров размерности n

        Return:
            Значение функции Розенброка в точке theta
        """

        result = 0.0
        for i in range(len(theta) - 1):
            result += 100 * (theta[i + 1] - theta[i] ** 2) ** 2 + (1 - theta[i]) ** 2
        return result


class ExponentialFit(TargetFunction):
    """Модель нелинейной регрессии y = a*exp(-b*x) + c."""

    def __init__(self, x_data: ArrayLike, y_data: ArrayLike) -> None:
        """Сохраняет экспериментальные точки для аппроксимации."""
        self.x = np.asarray(x_data, dtype=float)
        self.y = np.asarray(y_data, dtype=float)

    def model(self, theta: ArrayLike, x: ArrayLike) -> FloatArray:
        """Вычисляет экспоненциальную модель в заданных точках x."""
        a, b, c = theta
        return a * np.exp(-b * np.asarray(x)) + c

    def residuals(self, theta: ArrayLike) -> FloatArray:
        """Возвращает вектор разностей модели и наблюдений."""
        return self.model(theta, self.x) - self.y

    def f(self, theta: ArrayLike) -> float:
        """Возвращает сумму квадратов невязок."""
        r = self.residuals(theta)
        return float(r @ r)

    def jacobian(self, theta: ArrayLike) -> FloatArray:
        """Вычисляет матрицу Якоби вектора невязок."""
        a, b, _c = theta
        e = np.exp(-b * self.x)
        return np.column_stack((e, -a * self.x * e, np.ones_like(self.x)))

    def grad_analytic(self, theta: ArrayLike) -> FloatArray:
        """Вычисляет аналитический градиент суммы квадратов невязок."""
        return 2.0 * self.jacobian(theta).T @ self.residuals(theta)

    def hessian_analytic(self, theta: ArrayLike) -> FloatArray:
        """Возвращает приближение Гессиана через матрицу Якоби."""
        jacobian_matrix = self.jacobian(theta)
        return 2.0 * jacobian_matrix.T @ jacobian_matrix
