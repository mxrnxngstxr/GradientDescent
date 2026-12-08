"""Алгоритмы численной оптимизации."""
import numpy as np
from abc import ABC
from realization.functions import targetFunction

class Optimizer(ABC):
    """Абстрактный базовый класс для оптимизаторов на основе градиентного спуска."""

    def optimize(self, f, theta_0, limIter, methodGrad):
        """Запуск процесса оптимизации целевой функции."""


class FGD(Optimizer):
    """Градиентный спуск (Fixed Gradient Descent)."""

    def __init__(self, lambdaMethod, eps, limIter):
        """Инициализация метода градиентного спуска.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            eps : Порог нормы градиента для остановки
            limIter : Максимальное число итераций
        """

        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f: targetFunction, theta_0, methodGrad):
        """Запуск градиентного спуска для минимизации целевой функции.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            methodGrad : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = theta_0.copy()
        traectoria = [theta.copy()]
        for i in range(self.limIter):
            g = f.grad(theta, methodGrad, 1e-6)
            if np.linalg.norm(g) < self.eps:
                break
            lambdaStep = self.lambdaMethod.stepLambda(f, theta, g)
            thetaNext = theta - lambdaStep * g
            traectoria.append(thetaNext)
            theta = thetaNext
        return theta, f.f(theta), traectoria


class CWGD(Optimizer):
    """Координатный градиентный спуск (Coordinate-Wise Gradient Descent)."""

    def __init__(self, lambdaMethod, random=True):
        """Инициализация метода координатного градиентного спуска.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            random : Если True — координаты на каждой
                итерации обходятся в случайном порядке
                Если False — в порядке 0, 1, ..., n-1
        """

        self.eps = 1e-6
        self.limIter = 1000
        self.random = random
        self.lambdaMethod = lambdaMethod

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск координатного градиентного спуска.

        Args:
            f : Объект целевой функции,
            theta_0 : Начальное приближение
            limIter : Максимальное число внешних итераций
            methodGrad : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек

        """
        theta = theta_0.copy()
        traectoria = [theta.copy()]
        n = len(theta)

        for iteration in range(limIter):
            if self.random:
                indices = np.random.permutation(n)
            else:
                indices = np.arange(n)

            for j in indices:
                grad = f.grad(theta, methodGrad, 1e-6)
                lambdaStep = self.lambdaMethod.stepLambda(f, theta, grad)
                theta[j] = theta[j] - lambdaStep * grad[j]

            traectoria.append(theta.copy())

        return theta, f.f(theta), traectoria


class MomentumGD(Optimizer):
    def __init__(self, lambdaMethod, b=0.95, eps=1e-6, limIter=1000):
        self.b = b
        self.lambdaMethod = lambdaMethod
        self.eps = 1e-6
        self.limIter = 1000

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск координатного градиентного спуска.

        Args:
            f : Объект целевой функции,
            theta_0 : Начальное приближение
            limIter : Максимальное число внешних итераций
            methodGrad : Способ вычисления градиента

        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """
        theta = theta_0.copy()
        traectoria = [theta]
        V = np.zeros_like(theta)
        for i in range(limIter):
            g = f.grad(theta, methodGrad, 1e-6)
            V = self.b * V + (1 - self.b) * g
            lambdaStep = self.lambdaMethod.stepLambda(f, theta, V)
            theta = theta - lambdaStep * V
            traectoria.append(theta)
        return theta, f.f(theta), traectoria


class NesterovGD(Optimizer):
    """Градиентный спуск Нестерова."""

    def __init__(self, lambdaMethod, b=0.9, eps=1e-6, limIter=1000):
        """Инициализация метода градиентного спуска Нестерова.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            b : Коэффициент импульса (momentum)
            eps : Порог нормы для критериев остановки
            limIter : Максимальное число итераций
        """

        self.b = b
        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск градиентного спуска Нестерова.


        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """
        theta = np.array(theta_0.copy(), dtype=float)
        traectoria = [theta.copy()]

        V = np.zeros_like(theta)

        for i in range(limIter):
            g = f.grad(theta, methodGrad, 1e-6)

            if np.linalg.norm(g) < self.eps:
                break

            lambdaStep = self.lambdaMethod.stepLambda(f, theta, -g)
            theta_lookahead = theta - lambdaStep * self.b * V
            g_lookahead = f.grad(theta_lookahead, methodGrad, 1e-6)
            V = self.b * V + g_lookahead
            theta = theta - lambdaStep * V
            traectoria.append(theta.copy())

            if np.linalg.norm(lambdaStep * V) < self.eps:
                break

        return theta, f.f(theta), traectoria


class AdaGrad(Optimizer):
    """Адаптивный градиентный спуск (AdaGrad)."""

    def __init__(self, lambdaMethod, eps=1e-6, limIter=1000):
        """Инициализация метода адаптивного градиентного спуска.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            eps : Малая добавка для устойчивости деления
            limIter : Максимальное число итераций
        """
        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск метода адаптивного градиентного спуска.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = np.array(theta_0.copy())
        traectoria = [theta]
        G = np.zeros_like(theta)
        for i in range(limIter):
            g = f.grad(theta, methodGrad, 1e-6)
            G = G + g**2
            lambdaStep = self.lambdaMethod.stepLambda(f, theta, g)
            adaptive_step = lambdaStep / (np.sqrt(G) + self.eps)
            theta = theta - adaptive_step * g
            traectoria.append(theta)
        return theta, f.f(theta), traectoria


class RMSprop(Optimizer):
    """Метод RMSprop (Root Mean Square Propagation)."""

    def __init__(self, lambdaMethod, gamma=0.9, eps=1e-6, limIter=1000):
        """Инициализация метода RMSprop.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            gamma : Коэффициент затухания для скользящего среднего
            eps : Малая добавка для устойчивости деления
            limIter : Максимальное число итераций
        """

        super().__init__()
        self.lambdaMethod = lambdaMethod
        self.gamma = gamma
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск метода RMSprop.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = np.array(theta_0.copy(), dtype=float)
        traectoria = [theta]
        S = np.zeros_like(theta)
        for i in range(limIter):
            g = f.grad(theta, methodGrad, 1e-6)
            S = self.gamma * S + (1 - self.gamma) * g**2
            lambdaStep = self.lambdaMethod.stepLambda(f, theta, g)
            adaptive_step = lambdaStep / (np.sqrt(S) + self.eps)
            theta = theta - adaptive_step * g
            traectoria.append(theta)
        return theta, f.f(theta), traectoria


class Adam(Optimizer):
    """Метод Adam (Adaptive Moment Estimation)."""

    def __init__(self, lambdaMethod, b1, b2, eps=1e-6, limIter=1000):
        """Инициализация метода Adam.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            b1 : Коэффициент затухания для первого момента
            b2 : Коэффициент затухания для второго момента
            eps : Малая добавка для устойчивости деления
            limIter : Максимальное число итераций
        """

        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter
        self.b1 = b1
        self.b2 = b2

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad):
        """Запуск метода Adam.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = np.array(theta_0.copy(), dtype=float)
        traectoria = [theta]
        m = np.zeros_like(theta)
        V = np.zeros_like(theta)
        for i in range(1, limIter + 1):
            g = f.grad(theta, methodGrad, 1e-6)
            m = self.b1 * m + (1 - self.b1) * g
            V = self.b2 * V + (1 - self.b2) * g**2
            m_hat = m / (1 - self.b1**i)
            V_hat = V / (1 - self.b2**i)
            lambdaStep = self.lambdaMethod.stepLambda(f, theta, g)
            theta = theta - lambdaStep * m_hat / (np.sqrt(V_hat) + self.eps)
            traectoria.append(theta)
        return theta, f.f(theta), traectoria


class Nelder_Mead(Optimizer):
    """Метод Нелдера–Мида (симплекс-метод)."""

    def __init__(self, alpha=1, beta=0.5, gamma=2, sigma=0.5, eps=1e-6, limIter=100):
        """Инициализация метода Нелдера–Мида.

        Args:
            alpha : Коэффициент отражения
            beta : Коэффициент сжатия
            gamma : Коэффициент расширения
            sigma : Коэффициент сжатия симплекса к лучшей точке
            eps : Порог для критерия остановки
            limIter : Максимальное число итераций
        """
        self.eps = eps
        self.limIter = limIter
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.sigma = sigma

    def __make_simplex(self, theta_0):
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

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad=None):
        """Запуск метода Нелдера–Мида.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Не используется (метод безградиентный)
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история лучших точек симплекса на каждой итерации
        """

        simplex = self.__make_simplex(theta_0)
        traectoria = [np.array(simplex[0])]
        for i in range(limIter):
            values = np.array([f.f(p) for p in simplex])
            sorted_idx = np.argsort(values)

            # Критерий остановки: малый размер симплекса и разброс значений f.
            best_idx_now = sorted_idx[0]
            simplex_size = np.max(np.linalg.norm(
                np.asarray(simplex) - simplex[best_idx_now], axis=1
            ))
            if simplex_size < self.eps and np.ptp(values) < self.eps:
                break

            b_i = sorted_idx[0]
            g_i = sorted_idx[-2]
            w_i = sorted_idx[-1]

            b = simplex[b_i]
            _g = simplex[g_i]
            w = simplex[w_i]

            f_b = values[b_i]
            f_g = values[g_i]
            f_w = values[w_i]

            points = []

            for j in range(len(simplex)):
                if j != w_i:
                    points.append(simplex[j])
            centroid = np.mean(points, axis=0)
            otrajenie = centroid + self.alpha * (centroid - w)
            f_otraj = f.f(otrajenie)

            if f_b <= f_otraj < f_g:
                simplex[w_i] = otrajenie
                traectoria.append(np.array(simplex[b_i]))
                continue

            if f_otraj < f_b:
                rasshirenie = centroid + self.gamma * (otrajenie - centroid)
                f_ras = f.f(rasshirenie)
                if f_ras < f_otraj:
                    simplex[w_i] = rasshirenie
                else:
                    simplex[w_i] = otrajenie
                traectoria.append(np.array(simplex[b_i]))
                continue
            sjatie = centroid + self.beta * (w - centroid)
            f_sjatie = f.f(sjatie)

            if f_sjatie < f_w:
                simplex[w_i] = sjatie
                traectoria.append(np.array(simplex[b_i]))
                continue

            for j in range(len(simplex)):
                if j != b_i:
                    simplex[j] = b + self.sigma * (simplex[j] - b)
            traectoria.append(np.array(simplex[b_i]))
        values = np.array([f.f(p) for p in simplex])
        best_idx = np.argmin(values)
        best = simplex[best_idx]
        return best, f.f(best), traectoria


class Newton(Optimizer):
    """Метод Ньютона (второго порядка)."""

    def __init__(self, eps=1e-6, limIter=None, hessian_method="analit"):
        """Инициализация метода Ньютона.

        Args:
            eps : Порог нормы для критериев остановки
            limIter : Максимальное число итераций
            hessian_method : Способ вычисления Гессиана
        """

        self.eps = eps
        self.limIter = limIter
        self.hessian_method = hessian_method
        self.h = 1e-5

    def _hessian_numerical(self, f, theta):
        """Численное вычисление Гессиана методом конечных разностей.

        Args:
            f : Объект целевой функции
            theta : Точка, в которой вычисляется Гессиан
        Return:
            H : Симметричная матрица Гессиана размера (n, n)
        """

        n = len(theta)
        H = np.zeros((n, n))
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
                H[i, j] = (f_ij - f_i - f_j + f0) / (h * h)
                H[j, i] = H[i, j]
        return H

    def optimize(self, f: targetFunction, theta_0, limIter, methodGrad=None):
        """Запуск метода Ньютона.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = np.array(theta_0, dtype=float)
        traectoria = [theta.copy()]
        for i in range(limIter):
            g = f.grad(theta, methodGrad, 1e-6)

            if np.linalg.norm(g) < self.eps:
                break

            if self.hessian_method == "analit":
                H = f.HessianAnalit(theta)
            else:
                H = self._hessian_numerical(f, theta)

            try:
                delta = np.linalg.solve(H, -g)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(H, -g, rcond=None)[0]

            if np.dot(g, delta) > 0:
                delta = -delta

            step_norm = np.linalg.norm(delta)
            if step_norm > 20.0:
                delta = delta / step_norm * 10.0

            theta = theta + delta
            traectoria.append(theta.copy())
            if np.linalg.norm(delta) < self.eps:
                break
        return theta, f.f(theta), traectoria


class BFGS(Optimizer):
    """Квазиньютоновский метод BFGS."""

    def __init__(self, lambdaMethod, eps=1e-6, limIter=100):
        """Инициализация метода BFGS.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            eps : Порог нормы градиента для критерия остановки
            limIter : Максимальное число итераций
        """

        self.eps = eps
        self.limIter = limIter
        self.lamdaMethod = lambdaMethod

    def optimize(self, f: targetFunction, theta_0, limIter=1000, methodGrad=None):
        """Запуск метода BFGS.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            methodGrad : Способ вычисления градиента
        Return:
            theta : найденная точка минимума
            f_value : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        n = len(theta_0)
        theta = np.array(theta_0)
        traectoria = [theta.copy()]
        B = np.eye(n)
        g = f.grad(theta, methodGrad, 1e-6)
        for i in range(limIter):

            if np.linalg.norm(g) < self.eps:
                break

            d_k = -B @ g

            if np.dot(g, d_k) >= 0:
                B = np.eye(n)
                d_k = -g

            lambdaStep = self.lamdaMethod.stepLambda(f, theta, -d_k)
            s_k = lambdaStep * d_k
            theta_new = theta + s_k
            g_new = f.grad(theta_new, methodGrad, 1e-6)
            y_k = g_new - g
            sy = np.dot(s_k, y_k)
            if sy > 1e-10:
                Bs = B @ y_k
                yBy = np.dot(y_k, Bs)
                # перемножение вектор-столбеца на вектор-строку,
                # создавая матрицу s_k * s_k^T
                term1 = np.outer(s_k, s_k) / sy
                term2 = np.outer(Bs, Bs) / yBy
                B = B + term1 - term2
            theta = theta_new
            g = g_new
            traectoria.append(theta.copy())
        return theta, f.f(theta), traectoria


class GradientDescent(Optimizer):
    """Метод градиентного спуска для задач наименьших квадратов."""

    def __init__(self, lambdaMethod, eps=1e-6, limIter=100):
        """Инициализация метода градиентного спуска.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            eps : Порог нормы градиента для критерия остановки
            limIter : Максимальное число итераций
        """

        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f, theta_0):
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

        theta = np.array(theta_0)
        traectoria = [theta.copy()]
        chi2_history = [f.f(theta)]

        for i in range(self.limIter):
            J = f.jacobian(theta)
            r = f.residuals(theta)

            g = 2 * J.T @ r

            h_gd = -g

            norm_h = np.linalg.norm(h_gd)
            if norm_h > 0:
                h_gd = h_gd / norm_h

            max_step = 0.1
            lam = min(self.lambdaMethod.stepLambda(f, theta, h_gd), max_step)

            theta = theta + lam * h_gd

            traectoria.append(theta.copy())
            chi2_history.append(f.f(theta))

            if np.linalg.norm(g) < self.eps:
                break

        return theta, f.f(theta), np.array(traectoria), np.array(chi2_history)


class GaussNewton(Optimizer):
    """Метод Гаусса–Ньютона для задач наименьших квадратов."""

    def __init__(self, lambdaMethod, eps=1e-6, limIter=100):
        """Инициализация метода Гаусса–Ньютона.

        Args:
            lambdaMethod : Стратегия выбора длины шага
            eps : Порог нормы шага для критерия остановки
            limIter : Максимальное число итераций
        """

        self.lambdaMethod = lambdaMethod
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f, theta_0):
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

        theta = np.array(theta_0)
        traectoria = [theta.copy()]
        chi2_history = [f.f(theta)]

        for i in range(self.limIter):
            J = f.jacobian(theta)
            r = f.residuals(theta)

            H = J.T @ J
            g = J.T @ r

            H_reg = H + 1e-8 * np.eye(len(theta))
            h_gn = np.linalg.solve(H_reg, g)

            lam = self.lambdaMethod.stepLambda(f, theta, -h_gn)

            theta = theta - lam * h_gn

            traectoria.append(theta.copy())
            chi2_history.append(f.f(theta))

            if np.linalg.norm(h_gn) < self.eps:
                break

        return theta, f.f(theta), np.array(traectoria), np.array(chi2_history)


class LevenbergMarquardt(Optimizer):
    """Метод Левенберга-Марквардта"""

    def __init__(
        self,
        lambda_init=0.01,
        lambda_down=3.0,
        lambda_up=2.0,
        rho_threshold=0.25,
        eps=1e-6,
        limIter=100,
    ):
        """Инициализация метода Левенберга–Марквардта.

        Args:
            lambda_init : Начальное значение параметра регуляризации
            lambda_down : Коэффициент уменьшения lambda при успешном шаге
            lambda_up : Коэффициент увеличения lambda при неудачном шаге
            rho_threshold : Порог отношения фактического/предсказанного убывания
            eps : Порог для критериев остановки
            limIter : Максимальное число итераций
        """

        super().__init__()
        self.lambda_init = lambda_init
        self.lambda_down = lambda_down
        self.lambda_up = lambda_up
        self.rho_threshold = rho_threshold
        self.eps = eps
        self.limIter = limIter

    def optimize(self, f, theta_0):
        """Запуск метода Левенберга–Марквардта.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
        Return:
            theta : найденная точка минимума
            khi2 : значение функции в найденной точке
            trajectory : история всех посещённых точек
        """

        theta = np.array(theta_0, dtype=float)
        traectoria = [theta.copy()]

        lambda_param = self.lambda_init
        khi2 = f.f(theta)

        for i in range(self.limIter):
            J = f.jacobian(theta)
            r = f.residuals(theta)

            JtWJ = J.T @ J
            JtWr = J.T @ r

            # Диагональ для регуляризации
            diag_JtWJ = np.diag(JtWJ).copy()
            diag_JtWJ[diag_JtWJ == 0] = 1e-10

            H_lm = JtWJ + lambda_param * np.diag(diag_JtWJ)

            try:
                h_lm = np.linalg.solve(H_lm, -JtWr)
            except np.linalg.LinAlgError:
                lambda_param *= self.lambda_up
                continue

            theta_new = theta + h_lm
            khi2_new = f.f(theta_new)

            chisl = khi2 - khi2_new

            znam = np.abs(np.dot(h_lm, lambda_param * np.diag(diag_JtWJ) @ h_lm + JtWr))

            if znam > 1e-12:
                rho = chisl / znam
            else:
                rho = 0.0

            if rho > self.rho_threshold:
                theta = theta_new
                khi2 = khi2_new
                lambda_param = max(lambda_param / self.lambda_down, 1e-9)
            else:
                lambda_param = min(lambda_param * self.lambda_up, 1e7)

            traectoria.append(theta.copy())

            if np.linalg.norm(h_lm) < self.eps:
                break
            if khi2 < self.eps:
                break

        return theta, khi2, traectoria


class PSO(Optimizer):
    """Метод роя частиц (Particle Swarm Optimization)."""

    def __init__(
        self, n_particles=20, xi=0.01, gamma=2, u_max=0.5, eps=1e-6, limIter=100
    ):
        """Инициализация метода роя частиц.

        Args:
            n_particles : Количество частиц в рое
            xi : Базовый коэффициент инерции
            gamma : Показатель степени для адаптивного коэффициента инерции
            u_max : Максимальная начальная скорость частиц
            eps : Порог для критерия остановки
            limIter : Максимальное число итераций
        """

        super().__init__()
        self.n_particles = n_particles
        self.xi = xi
        self.gamma = gamma
        self.u_max = u_max
        self.eps = eps
        self.limIter = limIter

    def optimize(
        self, f: targetFunction, theta_0, limIter=1000, bounds=None, methodGrad=None
    ):
        """Запуск метода роя частиц.

        Args:
            f : Объект целевой функции
            theta_0 : Начальное приближение
            limIter : Максимальное число итераций
            bounds : Границы поиска по каждой координате
            methodGrad : Не используется
        Return:
            X_GB : лучшая найденная точка
            F_GB : значение функции в лучшей точке
            history : словарь с историей (positions, velocities, X_GB, F_GB)
        """

        n = len(theta_0)
        M = self.n_particles

        if bounds is None:
            bounds = [(theta_0[i] - 2.0, theta_0[i] + 2.0) for i in range(n)]

        X = np.zeros((M, n))
        D = np.zeros((M, n))
        X_LB = np.zeros((M, n))
        F_LB = np.full(M, np.inf)

        for i in range(M):
            for j in range(n):
                X[i, j] = np.random.uniform(bounds[j][0], bounds[j][1])
                D[i, j] = np.random.uniform(0, self.u_max)
            X_LB[i] = X[i].copy()

        X_GB = np.zeros(n)
        F_GB = np.inf
        history = {
            "positions": [],
            "velocities": [],
            "X_GB": [],
            "F_GB": [],
        }

        for iteration in range(limIter):

            history["positions"].append(X.copy())
            history["velocities"].append(D.copy())
            history["X_GB"].append(X_GB.copy())
            history["F_GB"].append(F_GB)

            for i in range(M):
                F_k = f.f(X[i])

                if F_k < F_LB[i]:
                    F_LB[i] = F_k
                    X_LB[i] = X[i].copy()

                if F_k < F_GB:
                    F_GB = F_k
                    X_GB = X[i].copy()

            for i in range(M):
                F_k = f.f(X[i])

                max_f = max(F_GB, F_LB[i])
                exp_gb = np.exp(F_GB - max_f)
                exp_lb = np.exp(F_LB[i] - max_f)
                c1 = exp_gb / (exp_gb + exp_lb)
                c2 = exp_lb / (exp_gb + exp_lb)

                if F_k <= F_GB and F_k <= F_LB[i]:
                    omega = self.xi
                elif F_GB < F_k < F_LB[i]:
                    omega = (F_k - F_GB) ** self.gamma
                else:
                    omega = (2 * F_k - F_GB - F_LB[i]) ** self.gamma
                omega = min(omega, 0.99)

                r1 = np.random.random(n)
                r2 = np.random.random(n)
                alpha = c1 * r1 * (X_LB[i] - X[i]) + c2 * r2 * (X_GB - X[i])
                D[i] = omega * D[i] + alpha

                X[i] = X[i] + D[i]

                for j in range(n):
                    # Если значение меньше минимума, оно заменяется на минимум
                    # Если значение больше максимума, оно заменяется на максимум
                    X[i, j] = np.clip(X[i, j], bounds[j][0], bounds[j][1])

            if iteration > 0 and np.linalg.norm(X_GB - history["X_GB"][-2]) < self.eps:
                break

        return X_GB, F_GB, history

