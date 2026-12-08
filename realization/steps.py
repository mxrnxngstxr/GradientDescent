"""Стратегии выбора длины шага."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike

from realization.functions import TargetFunction


class LambdaMethod(ABC):
    """Абстрактный базовый класс для стратегий выбора шага."""

    @abstractmethod
    def step_length(
        self, f: TargetFunction, theta: ArrayLike, grad: ArrayLike
    ) -> float:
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

    def __init__(self, step_size: float = 0.01) -> None:
        """Инициализация.

        Args:
            step_size : Значение фиксированного шага
        """
        self.step_size = step_size

    def step_length(
        self, f: TargetFunction, theta: ArrayLike, grad: ArrayLike
    ) -> float:
        """Возвращает фиксированное значение шага.

        Args:
            f : Объект целевой функции
            theta (np.ndarray): Текущая точка [x, y]
            grad (np.ndarray): Вектор градиента

        Returns:
            Заранее заданное значение шага self.step_size.
        """

        return self.step_size


class TernarySearch(LambdaMethod):
    """Выбор шага методом золотого сечения."""

    def __init__(self, max_step_size: float = 1.0, epsilon: float = 1e-6) -> None:
        """Инициализация.

        Args:
            max_step_size : Верхняя граница отрезка поиска шага
            epsilon : Точность определения шага.
        """
        self.max_step_size = max_step_size
        self.epsilon = epsilon
        self.golden_ratio = (3 - np.sqrt(5)) / 2

    def step_length(
        self, f: TargetFunction, theta: ArrayLike, grad: ArrayLike
    ) -> float:
        """Вычисление оптимального шага методом золотого сечения.

        Args:
            f : Объект целевой функции
            theta : Текущая точка [x, y]
            grad : Вектор градиента

        Return:
            float: Приближённое значение lambda
        """

        a, b = 0, self.max_step_size
        while (b - a) > self.epsilon:
            middle1 = a + self.golden_ratio * (b - a)
            middle2 = b - self.golden_ratio * (b - a)
            if f.f(theta - middle1 * grad) < f.f(theta - middle2 * grad):
                b = middle2
            else:
                a = middle1
        return (b + a) / 2
