"""Целевые функции, их производные и модели для МНК."""
import numpy as np

class targetFunction:
    """Класс целевой функции для оптимизации."""

    def __init__(self):
        """Инициализация объекта целевой функции."""

    def f(self, theta):
        """Вычисление значения целевой функции в точке theta.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется значение функции

        Return:
            float: Значение целевой функции в точке theta
        """

    def grad(self, theta, method, eps):
        """Вычисление градиента целевой функции выбранным методом.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент
            method : Способ вычисления градиента
            eps : Шаг дифференцирования для численного

        Returns:
            Вектор градиента
        """
        if method == "analit":
            return self.GradAnalit(theta)
        elif method == "chisl":
            return self.GradChisl(theta, eps)

    def GradAnalit(self, theta):
        """Вычисление аналитического градиента целевой функции.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент

        Return:
            Вектор градиента
        """

    def GradChisl(self, theta, eps=1e-7):
        """Вычисление численного градиента.

        Args:
            theta : Вектор параметров [x, y], в котором вычисляется градиент
            eps : Шаг дифференцирования.

        Return:
            Вектор градиента
        """
        x, y = theta
        f0 = self.f(theta)
        df_dx = (self.f(np.array([x + eps, y])) - f0) / eps
        df_dy = (self.f(np.array([x, y + eps])) - f0) / eps
        return np.array([df_dx, df_dy])


class Rosenbrock(targetFunction):
    """Целевая функция Розенброка."""

    def f(self, theta):
        """Вычисление значения функции Розенброка в точке theta.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Значение функции
        """

        x, y = theta
        return (1 - x) ** 2 + 100 * (y - x**2) ** 2

    def GradAnalit(self, theta):
        """Аналитический градиент функции Розенброка.

        Args:
            theta : Вектор параметров [x, y].

        Return:
            Вектор градиента
        """

        x, y = theta
        gradX = -2 * (1 - x) - 400 * x * (y - x**2)
        gradY = 200 * (y - x**2)
        return np.array([gradX, gradY])

    def HessianAnalit(self, theta):
        """Аналитический Гессиан функции Розенброка.

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Гессиана размера (2, 2) в точке theta
        """
        x, y = theta
        H = np.zeros((2, 2))
        H[0, 0] = 2 - 400 * (y - 3 * x**2)
        H[0, 1] = -400 * x
        H[1, 0] = -400 * x
        H[1, 1] = 200
        return H

    def residuals(self, theta):
        """Вектор невязок r(theta), такой что f(theta) = sum(r_i^2).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Вектор невязок
        """

        x, y = theta
        return np.array([1 - x, 10 * (y - x**2)])

    def jacobian(self, theta):
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби размера (2, 2) в точке theta
        """

        x, _y = theta
        J = np.array([[-1.0, 0.0], [-20.0 * x, 10.0]])
        return J


class Himmelblay(targetFunction):
    """Целевая функция Химмельблау."""

    def f(self, theta):
        """Вычисление значения функции Химмельблау в точке theta.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Значение функции
        """
        x, y = theta
        return (x**2 + y - 11) ** 2 + (x + y**2 - 7) ** 2

    def GradAnalit(self, theta):
        """Аналитический градиент функции Химмельблау.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Вектор градиента
        """
        x, y = theta
        gradX = 4 * x * (x**2 + y - 11) + 2 * (x + y**2 - 7)
        gradY = 2 * (x**2 + y - 11) + 4 * y * (x + y**2 - 7)
        return np.array([gradX, gradY])

    def HessianAnalit(self, theta):
        """Аналитический Гессиан функции Химмельблау.

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Гессиана размера (2, 2) в точке theta.
        """
        x, y = theta
        H = np.zeros((2, 2))
        H[0, 0] = 12 * x**2 + 4 * y - 42
        H[0, 1] = 4 * x + 4 * y
        H[1, 0] = 4 * x + 4 * y
        H[1, 1] = 12 * y**2 + 4 * x - 26
        return H

    def residuals(self, theta):
        """Вектор невязок r(theta), такой что f(theta) = sum(r_i^2).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Вектор невязок
        """
        x, y = theta
        return np.array([x**2 + y - 11, x + y**2 - 7])

    def jacobian(self, theta):
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби размера (2, 2) в точке theta
        """
        x, y = theta
        J = np.array([[2 * x, 1], [1, 2 * y]])
        return J


class Rastrigin(targetFunction):
    """Целевая функция Растригина."""

    def f(self, theta):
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

    def GradAnalit(self, theta):
        """Аналитический градиент функции Растригина.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Вектор градиента
        """

        x, y = theta
        gradX = 2 * x + 20 * np.pi * np.sin(2 * np.pi * x)
        gradY = 2 * y + 20 * np.pi * np.sin(2 * np.pi * y)
        return np.array([gradX, gradY])

    def HessianAnalit(self, theta):
        """Аналитический Гессиан функции Растригина.

        Args:
            theta : Вектор параметров [x, y]

        Return:
            Диагональная матрица Гессиана размера (2, 2) в точке theta.
        """

        x, y = theta
        H = np.zeros((2, 2))
        H[0, 0] = 2 + 40 * np.pi**2 * np.cos(2 * np.pi * x)
        H[0, 1] = 0
        H[1, 0] = 0
        H[1, 1] = 2 + 40 * np.pi**2 * np.cos(2 * np.pi * y)
        return H

    def residuals(self, theta):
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

    def jacobian(self, theta):
        """Матрица Якоби вектора невязок r(theta).

        Args:
            theta : Вектор параметров [x, y]

        Returns:
            Матрица Якоби
        """

        x, y = theta
        J = np.array(
            [
                [0, 0],
                [1, 0],
                [0, 1],
                [np.sqrt(20) * np.pi * np.cos(np.pi * x), 0],
                [0, np.sqrt(20) * np.pi * np.cos(np.pi * y)],
            ]
        )
        return J


class RosenbrockND(targetFunction):
    """N-мерное обобщение функции Розенброка."""

    def __init__(self, n=6):
        """Инициализация n-мерной функции Розенброка.

        Args:
            n : Размерность пространства параметров
        """

        self.n = n

    def f(self, theta):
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


class ExponentialFit(targetFunction):
    """Модель нелинейной регрессии y = a*exp(-b*x) + c."""

    def __init__(self, x_data, y_data):
        self.x = np.asarray(x_data, dtype=float)
        self.y = np.asarray(y_data, dtype=float)

    def model(self, theta, x):
        a, b, c = theta
        return a * np.exp(-b * np.asarray(x)) + c

    def residuals(self, theta):
        return self.model(theta, self.x) - self.y

    def f(self, theta):
        r = self.residuals(theta)
        return float(r @ r)

    def jacobian(self, theta):
        a, b, _c = theta
        e = np.exp(-b * self.x)
        return np.column_stack((e, -a * self.x * e, np.ones_like(self.x)))

    def GradAnalit(self, theta):
        return 2.0 * self.jacobian(theta).T @ self.residuals(theta)

    def HessianAnalit(self, theta):
        J = self.jacobian(theta)
        return 2.0 * J.T @ J

