"1d optimization"
from math import sin, cos, atan, log1p, ceil
import heapq
import numpy as np
import matplotlib.pyplot as plt

GOLDEN = (1 + 5 ** 0.5) / 2

# ---------------------------------------------------------------- п.2: функция
def f(x):   return x ** 3 - 3 * sin(x)
def df(x):  return 3 * x ** 2 - 3 * cos(x)
def d2f(x): return 6 * x + 3 * sin(x)
A, B = 0.0, 1.0


# ------------------------------------------- п.4: разностные аналоги производных
H1, H2 = 1e-6, 1e-4

def fd_first(F, kind, h=H1):
    if kind == 'left':    return lambda x: (F(x) - F(x - h)) / h
    if kind == 'right':   return lambda x: (F(x + h) - F(x)) / h
    if kind == 'central': return lambda x: (F(x + h) - F(x - h)) / (2 * h)
    raise ValueError(kind)

def fd_second(F, h=H2):
    return lambda x: (F(x + h) - 2 * F(x) + F(x - h)) / h ** 2


# ============================================================ МЕТОДЫ (п.1)
# ---- без производных -------------------------------------------------------
def brute_force(F, a, b, eps):
    """Перебор: равномерная сетка с шагом <= eps, берём лучшую точку."""
    n = ceil(round((b - a) / eps,9))
    xs = [a + i * (b - a) / n for i in range(n + 1)]
    return min(xs, key=F)


def bitwise(F, a, b, eps):
    """Поразрядный поиск (методичка, 2.3). Идём с шагом h, пока f убывает.
    Как только f(x_i) <= f(x_{i+1}) (или следующая точка вышла за отрезок),
    шаг уменьшаем в 4 раза и идём в обратную сторону, начиная с последней
    вычисленной точки. Конец: проход закончен и |h| <= eps."""
    x, h = a, (b - a) / 4                 # начальный шаг, как в примере 2.4
    fx = F(x)
    xbest, fbest = x, fx
    while True:
        while True:                       # проход в текущем направлении
            xn = x + h
            if not (a <= xn <= b):        # точка совпала/вышла за конец отрезка
                break
            fn = F(xn)
            if fn < fbest:
                xbest, fbest = xn, fn
            if fn < fx:                   # f убывает - идём дальше
                x, fx = xn, fn
            else:                         # f(x_i) <= f(x_{i+1}): проход окончен,
                x, fx = xn, fn            # новый проход начнём из x_{i+1}
                break
        if abs(h) <= eps:
            return xbest
        h = -h / 4


def dichotomy(F, a, b, eps, delta=None):
    """Дихотомия (методичка, 2.4): x1,x2 вблизи середины, расстояние delta
    (0 < delta < 2*eps; как в примере 2.5 берём 0.2*eps). Конец, когда
    eps_n = (b-a)/2 <= eps. Два вычисления f на итерацию."""
    if delta is None:
        delta = 0.2 * eps
    while True:
        x1 = (a + b - delta) / 2
        x2 = (a + b + delta) / 2
        if F(x1) <= F(x2):
            b = x2
        else:
            a = x1
        if (b - a) / 2 <= eps:
            break
    return (a + b) / 2


def golden(F, a, b, eps):
    """Золотое сечение (методичка, 2.5). Пробные точки по (2.6), на каждой
    итерации - одно новое f. eps_n = (b-a)/2, на каждой итерации eps_n *= tau."""
    tau = (5 ** 0.5 - 1) / 2
    x1 = a + (3 - 5 ** 0.5) / 2 * (b - a)
    x2 = a + (5 ** 0.5 - 1) / 2 * (b - a)
    f1, f2 = F(x1), F(x2)
    eps_n = (b - a) / 2
    while eps_n > eps:
        if f1 <= f2:
            b = x2
            x2, f2 = x1, f1
            x1 = b - tau * (b - a)
            f1 = F(x1)
        else:
            a = x1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a)   # в методичке опечатка: там b - tau*(b-a), это точка x1
            f2 = F(x2)
        eps_n *= tau
    return (a + b) / 2


def _start_triple(F, a, b):
    """Три точки x1<x2<x3 с f1 >= f2 <= f3 (2.9): итерации золотого сечения,
    пока для пробных точек и одного из концов отрезка не выполнится (2.9)."""
    tau = (5 ** 0.5 - 1) / 2
    fa, fb = F(a), F(b)
    x1, x2 = a + (1 - tau) * (b - a), a + tau * (b - a)
    f1, f2 = F(x1), F(x2)
    for _ in range(100):
        if fa >= f1 <= f2:
            return (a, x1, x2), (fa, f1, f2)
        if f1 >= f2 <= fb:
            return (x1, x2, b), (f1, f2, fb)
        if f1 <= f2:
            b, fb = x2, f2
            x2, f2 = x1, f1
            x1 = b - tau * (b - a); f1 = F(x1)
        else:
            a, fa = x1, f1
            x1, f1 = x2, f2
            x2 = a + tau * (b - a); f2 = F(x2)
    return (a, x1, x2), (fa, f1, f2)      # минимум у границы: берём что есть


def parabolas(F, a, b, eps, max_iter=100):
    """Метод парабол (методичка, 2.7): коэффициенты (2.10), вершина (2.11).
    Конец: |xbar_k - xbar_{k-1}| <= eps. Одно новое f на итерацию."""
    (x1, x2, x3), (f1, f2, f3) = _start_triple(F, a, b)
    xbar_prev = None
    for _ in range(max_iter):
        a1 = (f2 - f1) / (x2 - x1)
        a2 = ((f3 - f1) / (x3 - x1) - a1) / (x3 - x2)
        if a2 == 0:
            return x2
        xbar = 0.5 * (x1 + x2 - a1 / a2)
        if xbar_prev is not None and abs(xbar - xbar_prev) <= eps:
            return xbar
        if not (x1 < xbar < x3) or xbar == x2:
            return xbar
        fbar = F(xbar)
        xbar_prev = xbar
        if xbar < x2:
            if fbar >= f2: x1, f1 = xbar, fbar                   # x* в [xbar, x3]
            else:          x3, f3, x2, f2 = x2, f2, xbar, fbar   # x* в [x1, x2]
        else:
            if f2 >= fbar: x1, f1, x2, f2 = x2, f2, xbar, fbar   # x* в [x2, x3]
            else:          x3, f3 = xbar, fbar                   # x* в [x1, xbar]
    return xbar_prev if xbar_prev is not None else x2


def doubling_step(F, a, b, h0, eps):
    """Удвоение шага (исправленный вариант): от левого конца идём вправо,
    удваивая шаг, пока f убывает. Минимум оказывается на [prev, xn];
    дальше сужаем отрезок золотым сечением."""
    x, h = a, h0
    fx = F(x)
    prev = x
    while True:
        xn = min(x + h, b)
        fn = F(xn)
        if fn >= fx or xn == b:
            break
        prev, x, fx = x, xn, fn
        h *= 2
    return golden(F, prev, xn, eps)


# с производными
def midpoint(dF, a, b, eps, max_iter=200):
    """Средней точки (методичка, 3.1): xbar=(a+b)/2, конец при |f'(xbar)| <= eps."""
    xbar = (a + b) / 2
    for _ in range(max_iter):
        xbar = (a + b) / 2
        d = dF(xbar)
        if abs(d) <= eps:
            break
        if d > 0: b = xbar
        else:     a = xbar
    return xbar


def chord(dF, a, b, eps, max_iter=200):
    """Хорд (методичка, 3.2): xt по (3.2), конец при |f'(xt)| <= eps.
    Если f'(a), f'(b) одного знака, минимум на конце отрезка."""
    da, db = dF(a), dF(b)
    if da >= 0:
        return a
    if db <= 0:
        return b
    xt = a
    for _ in range(max_iter):
        xt = a - da / (da - db) * (a - b)
        dx = dF(xt)
        if abs(dx) <= eps:
            break
        if dx > 0: b, db = xt, dx
        else:      a, da = xt, dx
    return xt


def newton(dF, d2F, x0, eps, max_iter=100):
    """Ньютон (методичка, 3.3): x_{k+1} = x_k - f'(x_k)/f''(x_k),
    конец при |f'(x_k)| <= eps. abs(x) > 1e8 - защита от расходимости."""
    x = x0
    for _ in range(max_iter):
        d = dF(x)
        if abs(d) <= eps:
            break
        d2 = d2F(x)
        if d2 == 0:
            break
        x -= d / d2
        if abs(x) > 1e8:
            break
    return x


def newton_raphson(dF, d2F, x0, eps, max_iter=200):
    """Ньютон-Рафсон (методичка, 3.4): x_{k+1} = x_k - tau_k f'/f'',
    tau_k = f'(x_k)^2 / (f'(x_k)^2 + f'(xt)^2), xt = x_k - f'(x_k)/f''(x_k).
    Конец при |f'(x_k)| <= eps."""
    x = x0
    for _ in range(max_iter):
        d = dF(x)
        if abs(d) <= eps:
            break
        d2 = d2F(x)
        if d2 == 0:
            break
        step = d / d2
        dt = dF(x - step)
        tau = d * d / (d * d + dt * dt)
        x -= tau * step
        if abs(x) > 1e8:
            break
    return x


def marquardt(F, dF, d2F, x0, eps, mu0=None, max_iter=200):
    """Марквардт (методичка, 3.4): x_{k+1} = x_k - f'(x_k)/(f''(x_k) + mu_k).
    mu_0 - на порядок больше f''(x0); mu_{k+1} = mu_k/2, если f уменьшилась,
    иначе 2*mu_k. Новая точка принимается всегда. Конец: |f'(x_k)| <= eps."""
    x = x0
    mu = 10 * abs(d2F(x0)) if mu0 is None else mu0
    for _ in range(max_iter):
        d = dF(x)
        if abs(d) <= eps:
            break
        den = d2F(x) + mu
        if den == 0:
            break
        xn = x - d / den
        mu = mu / 2 if F(xn) < F(x) else 2 * mu
        x = xn
        if abs(x) > 1e8:
            break
    return x


# 6) глобальный поиск
def piyavskii(F, a, b, L, eps, max_iter=100000):
    """Метод ломаных (методичка, 3.5). Пары (x, p) - вершины ломаной, хранятся
    в куче по p. Шаг 1: (3.10). Шаг 2: берём пару с минимальным p, считаем f(x*).
    Шаг 3: delta_k = f(x*) - p* <= eps -> конец. Шаг 4: (3.11), (3.12).
    Возвращает (x*, f(x*), число вычислений f)."""
    fa, fb = F(a), F(b)
    x0 = (fa - fb + L * (a + b)) / (2 * L)
    y0 = (fa + fb + L * (a - b)) / 2
    heap = [(y0, x0)]
    n = 2
    for _ in range(max_iter):
        p, x = heapq.heappop(heap)
        fx = F(x); n += 1
        delta_k = fx - p
        if delta_k <= eps:
            break
        D = delta_k / (2 * L)
        p_new = (fx + p) / 2
        heapq.heappush(heap, (p_new, x - D))
        heapq.heappush(heap, (p_new, x + D))
    return x, fx, n


###############################################
################ ЭЖксперименты ################
###############################################

class Counted:
    """Обёртка: считает, сколько раз вызвали функцию (это и есть N)."""
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def __call__(self, x):
        self.n += 1
        return self.fn(x)


EPS_LIST = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
XSTAR = newton(df, d2f, 1.0, 1e-14)        # «точное» решение для сравнения

NO_DER = {
    'перебор':         lambda F, dF, d2F, eps: brute_force(F, A, B, eps),
    'поразрядный':     lambda F, dF, d2F, eps: bitwise(F, A, B, eps),
    'дихотомия':       lambda F, dF, d2F, eps: dichotomy(F, A, B, eps),
    'золотое сечение': lambda F, dF, d2F, eps: golden(F, A, B, eps),
    'парабол':         lambda F, dF, d2F, eps: parabolas(F, A, B, eps),
    #'удвоение шага':   lambda F, dF, d2F, eps: doubling_step(F, A, B, eps, eps),
}
WITH_DER = {
    'средней точки':   lambda F, dF, d2F, eps: midpoint(dF, A, B, eps),
    'хорд':            lambda F, dF, d2F, eps: chord(dF, A, B, eps),
    'Ньютона':         lambda F, dF, d2F, eps: newton(dF, d2F, B, eps),
}


def run(method, kind, eps):
    """kind: 'analytic' | 'left' | 'right' | 'central'. Возвращает (x, N)."""
    cf = Counted(f)
    if kind == 'analytic':
        cdf, cd2 = Counted(df), Counted(d2f)
    else:                                   # производные через разности от f
        cdf, cd2 = fd_first(cf, kind), fd_second(cf)
    x = method(cf, cdf, cd2, eps)
    n = cf.n + (cdf.n + cd2.n if kind == 'analytic' else 0)
    return x, n


def plot_test_function():
    xs = np.linspace(A, B, 400)
    plt.figure()
    plt.plot(xs, [f(x) for x in xs])
    plt.plot(XSTAR, f(XSTAR), 'ro', label=f'x* = {XSTAR:.6f}')
    plt.title('f(x) = x^3 - 3 sin x'); plt.grid(); plt.legend()


def part3_4():
    table = {}
    for name, m in NO_DER.items():
        table[(name, '-')] = [run(m, 'analytic', e) for e in EPS_LIST]
    for name, m in WITH_DER.items():
        for k in ('analytic', 'left', 'right', 'central'):
            table[(name, k)] = [run(m, k, e) for e in EPS_LIST]

    head = f"{'метод':<18}{'произв.':<10}" + ''.join(f'{e:>10.0e}' for e in EPS_LIST)
    print('\nN - число вычислений f и/или производных'); print(head)
    for (name, k), res in table.items():
        print(f'{name:<18}{k:<10}' + ''.join(f'{n:>10d}' for _, n in res))
    print('\n|x - x*|'); print(head)
    for (name, k), res in table.items():
        print(f'{name:<18}{k:<10}' + ''.join(f'{abs(x - XSTAR):>10.1e}' for x, _ in res))

    plt.figure()
    for (name, k), res in table.items():
        if k in ('-', 'analytic'):
            plt.loglog(EPS_LIST, [n for _, n in res], 'o-', label=name)
    plt.xlabel('eps'); plt.ylabel('N'); plt.grid(); plt.legend()
    plt.title('N(eps), аналитические производные')


# ---- п.5 --------------------------------------------------------------------
def g(x):   return x * atan(x) - 0.5 * log1p(x * x)   # log1p - чтобы не терять точность
def dg(x):  return atan(x)
def d2g(x): return 1 / (1 + x * x)


def part5():
    x0s = [0.5, 1.0, 1.3, 1.4, 1.5, 2.0, 5.0]
    variants = {'аналит. производные': (dg, d2g),
                'разностные (центр.)': (fd_first(g, 'central'), fd_second(g))}
    for vname, (d1, d2) in variants.items():
        print(f'\nп.5, {vname}; x* = 0')
        print(f"{'x0':>6}{'Ньютон':>14}{'Марквардт':>14}{'Ньютон-Рафсон':>16}")
        for x0 in x0s:
            print(f'{x0:6.2f}{newton(d1, d2, x0, 1e-8):14.3e}'
                  f'{marquardt(g, d1, d2, x0, 1e-8):14.3e}'
                  f'{newton_raphson(d1, d2, x0, 1e-8):16.3e}')
    xs = np.arange(0, 3, 0.01)
    bad = next((x for x in xs if abs(newton(dg, d2g, x, 1e-8)) > 1e-4), None)
    print(f'\nметод Ньютона сходится при |x0| < {bad} (первое плохое x0 на сетке 0.01)')


# ---- п.6 --------------------------------------------------------------------
def part6():
    # L: |(cos x/x^2)'| = |sin x/x^2 + 2cos x/x^3| <= 1 + 2 = 3 при x >= 1
    #    |(x/10 + 2 sin 4x)'| = |0.1 + 8 cos 4x| <= 8.1
    tasks = [('cos(x)/x^2',      lambda x: cos(x) / x ** 2,        1, 12, 3.0),
             ('x/10 + 2 sin 4x', lambda x: x / 10 + 2 * sin(4 * x), 0, 4, 8.1)]
    eps = 1e-3
    for name, F, a, b, L in tasks:
        cF = Counted(F)
        xb = brute_force(cF, a, b, eps)
        xp, fp, n = piyavskii(F, a, b, L, eps)
        print(f'\n{name} на [{a}; {b}]')
        print(f'  перебор:  x = {xb:.5f}, f = {F(xb):.6f}, N = {cF.n}')
        print(f'  ломаных:  x = {xp:.5f}, f = {fp:.6f}, N = {n}')
        xs = np.linspace(a, b, 1000)
        plt.figure()
        plt.plot(xs, [F(x) for x in xs])
        plt.plot(xb, F(xb), 'go', label='перебор')
        plt.plot(xp, fp, 'rx', label='ломаных')
        plt.title(f"6) {name}"); plt.grid(); plt.legend()


if __name__ == '__main__':
    plot_test_function()
    part3_4()
    part5()
    part6()
    plt.show()
