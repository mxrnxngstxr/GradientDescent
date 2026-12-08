"""Стратегии выбора длины шага."""
from abc import ABC
import numpy as np

class LambdaMethod(ABC):
    """Абстрактный базовый класс для стратегий выбора шага."""

    def stepLambda(self, f, theta, grad):
        """Вычисление длины шага lambda.

        Args:
            f : Объект целевой функции, предоставляющий метод f(theta)
            для вычисления значения
            theta : Текущая точка [x, y] в пространстве параметров
            grad : Вектор градиента

        Returns:
            float: Длина шага lambda для обновления точки:
                theta_new = theta - lambda * grad.
        """


class FixLambda(LambdaMethod):
    """Фиксированный шаг lambda."""

    def __init__(self, lambdaValue=0.01):
        """Инициализация.

        Args:
            lambdaValue : Значение фиксированного шага
        """
        self.lambdaValue = lambdaValue

    def stepLambda(self, f, theta, grad):
        """Возвращает фиксированное значение шага.

        Args:
            f : Объект целевой функции
            theta (np.ndarray): Текущая точка [x, y]
            grad (np.ndarray): Вектор градиента

        Returns:
            Заранее заданное значение шага self.lambdaValue.
        """

        return self.lambdaValue


class TernarySearch(LambdaMethod):
    """Выбор шага методом золотого сечения."""

    def __init__(self, lambdaMax=1.0, eps=1e-6):
        """Инициализация.

        Args:
            lambdaMax : Верхняя граница отрезка поиска шага
            eps : Точность определения шага.
        """
        self.lambdaMax = lambdaMax
        self.eps = eps
        self.goldenNum = (3 - np.sqrt(5)) / 2

    def stepLambda(self, f, theta, grad):
        """Вычисление оптимального шага методом золотого сечения.

        Args:
            f : Объект целевой функции
            theta : Текущая точка [x, y]
            grad : Вектор градиента

        Return:
            float: Приближённое значение lambda
        """

        a, b = 0, self.lambdaMax
        while (b - a) > self.eps:
            middle1 = a + self.goldenNum * (b - a)
            middle2 = b - self.goldenNum * (b - a)
            if f.f(theta - middle1 * grad) < f.f(theta - middle2 * grad):
                b = middle2
            else:
                a = middle1
        return (b + a) / 2

