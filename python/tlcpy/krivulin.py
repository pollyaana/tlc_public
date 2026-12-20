"""Методы Н. К. Кривулина минимаксной log-чебышевской аппроксимации на Python.

Отлаженный эталон для проверки C++-библиотеки tlc и аналогов. Те же три поколения:

* ``kio2020``  (М1) — Кривулин, Агеев 2019; Кривулин и др., КИО 2020 №2 §3.2:
  полные множества наилучших x = P(I ⊕ P_lk^- P)v и наихудших (Δ^{-1}11^T ⊕ λ^{-1}A)* v
  дифференцирующих решений.
* ``lca2026``  (М2) — Krivulin, IJAR 2024, леммы 7–8; arXiv:2601.17999, формулы (15),(16),(19),(22).
* ``mo``/``lo``/``lmo`` (М3) — Krivulin, IJAR 2024, теоремы 9–11 (с ограничениями Bx <= x).
* ``ahp``, ``gm`` — классические методы для сверки.
* ``lp_*`` — независимая проверка через линейное программирование в лог-шкале (scipy/HiGHS):
  совсем другой алгоритм, поэтому совпадение с тропическими формулами — сильный тест.

Max-алгебра: a ⊕ b = max(a, b), a ⊗ b = ab. Все векторы нормируются на максимум.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------- max-алгебра
def mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(A ⊗ B)_ij = max_k a_ik b_kj."""
    return np.max(A[:, :, None] * B[None, :, :], axis=1)


def spectral_radius(A: np.ndarray) -> float:
    """λ(A) = max по циклам среднего геометрического веса (алгоритм Карпа в лог-шкале, O(n^3))."""
    n = A.shape[0]
    with np.errstate(divide="ignore"):
        L = np.log(A)
    D = np.full((n + 1, n), -np.inf)
    D[0, :] = 0.0
    for k in range(1, n + 1):
        D[k] = np.max(D[k - 1][:, None] + L, axis=0)
    best = -np.inf
    for v in range(n):
        if D[n, v] == -np.inf:
            continue
        worst = min((D[n, v] - D[k, v]) / (n - k) for k in range(n) if D[k, v] > -np.inf)
        best = max(best, worst)
    return float(math.exp(best))


def spectral_radius_trace(A: np.ndarray) -> float:
    """λ(A) = ⊕_k tr^{1/k}(A^k) — «школьная» формула, как в аналогах (O(n^4))."""
    P = A.copy()
    lam = float(np.max(np.diag(P)))
    for k in range(2, A.shape[0] + 1):
        P = mul(P, A)
        lam = max(lam, float(np.max(np.diag(P))) ** (1.0 / k))
    return lam


def kleene_star(A: np.ndarray) -> np.ndarray:
    """A* = I ⊕ A ⊕ ... ⊕ A^{n-1} алгоритмом Флойда–Уоршелла (O(n^3)), требует λ(A) <= 1."""
    n = A.shape[0]
    S = A.copy()
    for k in range(n):
        S = np.maximum(S, S[:, [k]] * S[[k], :])
    S = np.maximum(S, np.eye(n))
    d = np.isclose(np.diag(S), 1.0, rtol=0, atol=1e-12)
    S[np.diag_indices(n)] = np.where(d, 1.0, np.diag(S))
    return S


def kleene_star_powers(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    S, P = np.eye(n), np.eye(n)
    for _ in range(1, n):
        P = mul(P, A)
        S = np.maximum(S, P)
    return S


def approx_equal(x, y, eps: float = EPS) -> bool:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return bool(np.all(np.abs(x - y) <= eps * np.maximum(1.0, np.maximum(np.abs(x), np.abs(y)))))


def normalize_max(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    return x / np.max(x)


def in_span(gens: List[np.ndarray], b: np.ndarray, eps: float = EPS) -> bool:
    """b ∈ span(gens)  <=>  G (b^- G)^- = b  (наибольшее решение Gx <= b)."""
    if not gens:
        return False
    y = np.zeros_like(b)
    for g in gens:
        y = np.maximum(y, g * np.min(b / g))
    return approx_equal(y, b, eps)


def independent_columns(cols: List[np.ndarray], eps: float = EPS) -> List[np.ndarray]:
    """Нормированные на максимум, без повторов и без тропически зависимых (ранние сохраняются)."""
    G: List[np.ndarray] = []
    for c in cols:
        c = normalize_max(c)
        if not any(approx_equal(c, g, eps) for g in G):
            G.append(c)
    alive = [True] * len(G)
    for j in reversed(range(len(G))):
        others = [G[t] for t in range(len(G)) if t != j and alive[t]]
        if others and in_span(others, G[j], eps):
            alive[j] = False
    return [g for g, a in zip(G, alive) if a]


def approximation_error(A: np.ndarray, x: np.ndarray) -> float:
    """max_ij a_ij x_j / x_i — целевая функция задачи (1)."""
    return float(np.max(A * x[None, :] / x[:, None]))


def weighted_sum(A: List[np.ndarray], w: np.ndarray) -> np.ndarray:
    return np.max(np.stack([wk * Ak for wk, Ak in zip(w, A)]), axis=0)


def ratio(x: np.ndarray) -> float:
    return float(np.max(x) / np.min(x))


# --------------------------------------------------------------- счётчики
@dataclass
class Stats:
    spectral: int = 0
    kleene: int = 0
    cache_hits: int = 0


@dataclass
class Single:
    lam: float
    star: np.ndarray
    generators: List[np.ndarray]

    @property
    def unique(self) -> bool:
        return len(self.generators) == 1


def solve_single(A: np.ndarray, stats: Optional[Stats] = None) -> Single:
    lam = spectral_radius(A)
    star = kleene_star(A / lam)
    if stats:
        stats.spectral += 1
        stats.kleene += 1
    return Single(lam, star, independent_columns(list(star.T)))


class _Cache:
    """Не решать дважды одну задачу для одинаковых векторов весов (B = D при w1 = w2)."""

    def __init__(self, A, stats, enabled=True):
        self.A, self.stats, self.enabled, self.items = A, stats, enabled, []

    def get(self, w):
        if self.enabled:
            for v, s in self.items:
                if approx_equal(v, w):
                    if self.stats:
                        self.stats.cache_hits += 1
                    return s
        s = solve_single(weighted_sum(self.A, w), self.stats)
        self.items.append((w, s))
        return s


# ------------------------------------------------------------ М1 (КИО 2020)
def best_differentiating(P: List[np.ndarray]) -> List[np.ndarray]:
    """x = P(I ⊕ P_lk^- P) v; столбец j равен p_j ⊕ (p_lj / p_lk) p_k."""
    if len(P) <= 1:
        return independent_columns(P)
    r = [ratio(p) for p in P]
    rmax = max(r)
    out = []
    for k, pk in enumerate(P):
        if not approx_equal(r[k], rmax):
            continue
        for l in range(len(pk)):
            if not approx_equal(pk[l], np.min(pk)):
                continue
            for pj in P:
                out.append(np.maximum(pj, pj[l] / pk[l] * pk))
    return independent_columns(out)


def worst_differentiating(A: np.ndarray, lam: float, star: Optional[np.ndarray] = None,
                          stats: Optional[Stats] = None) -> List[np.ndarray]:
    """(Δ^{-1} 11^T ⊕ λ^{-1}A)* v, Δ = 1^T (λ^{-1}A)* 1. Звезду можно передать готовой."""
    N = A / lam
    if star is None:
        star = kleene_star(N)
        if stats:
            stats.kleene += 1
    delta = float(np.max(star))
    M = kleene_star(np.maximum(N, 1.0 / delta))
    if stats:
        stats.kleene += 1
    return independent_columns(list(M.T))


@dataclass
class Kio2020:
    lam: float
    best_weights: List[np.ndarray]
    worst_weights: List[np.ndarray]
    mu: List[float]
    nu: List[float]
    best_ratings: List[np.ndarray]
    worst_ratings: List[np.ndarray]
    stats: Stats = field(default_factory=Stats)


def solve_kio2020(C, A, cache: bool = True) -> Kio2020:
    st = Stats()
    crit = solve_single(C, st)
    if crit.unique:
        wb = ww = crit.generators
    else:
        wb = best_differentiating(crit.generators)
        ww = worst_differentiating(C, crit.lam, crit.star if cache else None, st)
    ch = _Cache(A, st, cache)
    mu, nu, bsets, wsets = [], [], [], []
    for w in wb:
        s = ch.get(w)
        mu.append(s.lam)
        bsets += s.generators if s.unique else best_differentiating(s.generators)
    for w in ww:
        s = ch.get(w)
        nu.append(s.lam)
        D = weighted_sum(A, w)
        wsets += s.generators if s.unique else worst_differentiating(D, s.lam, s.star if cache else None, st)
    return Kio2020(crit.lam, wb, ww, mu, nu, independent_columns(bsets), independent_columns(wsets), st)


# ------------------------------------------------------- М2 (IJAR 2024 / 2026)
def best_columns(G: np.ndarray) -> List[np.ndarray]:
    """Столбцы с наибольшим ‖g‖‖g^-‖; из равных — покомпонентно минимальные."""
    r = [ratio(g) for g in G.T]
    rmax = max(r)
    cand: List[np.ndarray] = []
    for g, rj in zip(G.T, r):
        if approx_equal(rj, rmax):
            g = normalize_max(g)
            if not any(approx_equal(g, c) for c in cand):
                cand.append(g)
    return [a for i, a in enumerate(cand)
            if not any(j != i and np.all(b <= a * (1 + EPS)) for j, b in enumerate(cand))]


def worst_greatest(G: np.ndarray) -> np.ndarray:
    """x = (1^T G)^- — наибольший вектор с наименьшим max/min."""
    return normalize_max(1.0 / np.max(G, axis=0))


@dataclass
class Lca2026:
    lam: float
    D: np.ndarray
    best_weights: List[np.ndarray]
    worst_weights: np.ndarray
    mu: List[float]
    nu: float
    best_ratings: List[np.ndarray]
    worst_rating: np.ndarray
    stats: Stats = field(default_factory=Stats)


def solve_lca2026(C, A) -> Lca2026:
    st = Stats()
    lam = spectral_radius(C)
    D = kleene_star(C / lam)
    st.spectral += 1
    st.kleene += 1
    wb, v = best_columns(D), worst_greatest(D)
    ch = _Cache(A, st)
    mu, xs = [], []
    for w in wb:
        s = ch.get(w)
        mu.append(s.lam)
        for x in best_columns(s.star):
            if not any(approx_equal(x, y) for y in xs):
                xs.append(x)
    s = ch.get(v)
    return Lca2026(lam, D, wb, v, mu, s.lam, xs, worst_greatest(s.star), st)


# ------------------------------------------------------------- М3 (IJAR 2024)
def theta_constrained(A: np.ndarray, Bstar: np.ndarray) -> float:
    """min_{Bx<=x} max a_ij x_j/x_i = λ(A ⊗ B*)."""
    return spectral_radius(mul(A, Bstar))


def theta_theorem3(A: np.ndarray, B: np.ndarray) -> float:
    """Формула теоремы 3 IJAR 2024 прямым перебором (только для проверки, n <= 6)."""
    n = A.shape[0]
    Bp = [np.eye(n)]
    for _ in range(n):
        Bp.append(mul(Bp[-1], B))
    best = 0.0
    for k in range(1, n + 1):
        for idx in itertools.product(range(n - k + 1), repeat=k):
            if sum(idx) > n - k:
                continue
            P = np.eye(n)
            for i in idx:
                P = mul(mul(P, A), Bp[i])
            best = max(best, float(np.max(np.diag(P))) ** (1.0 / k))
    return best


def principal_eigenvector(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(A)
    v = np.abs(np.real(vecs[:, np.argmax(np.real(vals))]))
    return v / v.sum()


def priority_from_ahp(C: np.ndarray) -> List[int]:
    w = principal_eigenvector(C)
    return sorted(range(len(w)), key=lambda i: (-round(w[i], 12), i))


@dataclass
class Multi:
    mode: str
    order: List[int]
    theta: List[float] = field(default_factory=list)
    active: List[List[int]] = field(default_factory=list)
    G: Optional[np.ndarray] = None
    best: List[np.ndarray] = field(default_factory=list)
    worst: Optional[np.ndarray] = None
    steps: int = 0


def solve_multiobjective(p, mode: str) -> Multi:
    n, m = p.n, p.m
    r = Multi(mode, list(p.order) if p.order else priority_from_ahp(p.C))
    B0 = p.bound_matrix()

    def finish(Bs) -> bool:
        r.G = kleene_star(Bs)
        r.best, r.worst = best_columns(r.G), worst_greatest(r.G)
        r.steps += 1
        return len(r.best) == 1 and approx_equal(r.best[0], r.worst)

    if mode == "mo":
        A = np.max(np.stack(p.A), axis=0)
        r.theta.append(theta_constrained(A, kleene_star(B0)))
        finish(np.maximum(A / r.theta[-1], B0))
    elif mode == "lo":
        B = B0
        for s in range(m):
            Cs = p.A[r.order[s]]
            r.theta.append(theta_constrained(Cs, kleene_star(B)))
            B = np.maximum(Cs / r.theta[-1], B)
            if finish(B):
                break
    elif mode == "lmo":
        I, B = list(range(m)), B0
        for _ in range(m):
            if not I:
                break
            As = np.max(np.stack([p.A[l] for l in I]), axis=0)
            r.theta.append(theta_constrained(As, kleene_star(B)))
            B = np.maximum(As / r.theta[-1], B)
            unique = finish(B)
            nxt = [l for l in I if r.theta[-1] > theta_constrained(p.A[l], r.G) * (1 + 1e-9)]
            r.active.append(nxt)
            if unique:
                break
            I = nxt
    else:
        raise ValueError(mode)
    return r


# ---------------------------------------------------------- AHP и GM
def solve_ahp(C, A) -> np.ndarray:
    w = principal_eigenvector(C)
    return sum(wk * principal_eigenvector(Ak) for wk, Ak in zip(w, A))


def solve_gm(C, A) -> np.ndarray:
    g = lambda M: np.exp(np.mean(np.log(M), axis=1))
    w = g(C)
    w = w / w.sum()
    return np.exp(sum(wk * np.log(g(Ak)) for wk, Ak in zip(w, A)))


# -------------------------------------------- независимая проверка через ЛП
def _lp():
    from scipy.optimize import linprog  # импорт по требованию: scipy нужен только для проверки
    return linprog


def lp_lambda(A: np.ndarray, B: Optional[np.ndarray] = None) -> float:
    """log λ = min t: log a_ij + y_j - y_i <= t (и log b_ij + y_j - y_i <= 0 при ограничениях)."""
    n = A.shape[0]
    rows, rhs = [], []
    for i in range(n):
        for j in range(n):
            r = np.zeros(n + 1)
            r[j] += 1
            r[i] -= 1
            r[n] = -1
            rows.append(r)
            rhs.append(-math.log(A[i, j]))
            if B is not None and B[i, j] > 0:
                r2 = r.copy()
                r2[n] = 0
                rows.append(r2)
                rhs.append(-math.log(B[i, j]))
    c = np.zeros(n + 1)
    c[n] = 1
    bounds = [(0, 0)] + [(None, None)] * n  # y_0 = 0 (масштаб)
    res = _lp()(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return float(math.exp(res.x[n]))


def _solution_set_rows(A, lam):
    n = A.shape[0]
    rows, rhs = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                r = np.zeros(n)
                r[j] += 1
                r[i] -= 1
                rows.append(r)
                rhs.append(math.log(lam / A[i, j]) + 1e-12)
    return rows, rhs


def lp_best_ratio(A: np.ndarray, lam: float) -> float:
    """max по множеству решений max_i x_i / min_i x_i (перебор пар (k, l), ЛП на каждую)."""
    n = A.shape[0]
    rows, rhs = _solution_set_rows(A, lam)
    best = 0.0
    for k in range(n):
        for l in range(n):
            if k == l:
                continue
            c = np.zeros(n)
            c[k], c[l] = -1, 1
            res = _lp()(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                        bounds=[(None, None)] * n, method="highs")
            if res.status == 0:
                best = max(best, -res.fun)
    return float(math.exp(best))


def lp_worst_ratio(A: np.ndarray, lam: float) -> float:
    """min по множеству решений max_i x_i / min_i x_i: min s, y_i - y_j <= s."""
    n = A.shape[0]
    rows, rhs = _solution_set_rows(A, lam)
    rows = [np.append(r, 0.0) for r in rows]
    for i in range(n):
        for j in range(n):
            if i != j:
                r = np.zeros(n + 1)
                r[i], r[j], r[n] = 1, -1, -1
                rows.append(r)
                rhs.append(0.0)
    c = np.zeros(n + 1)
    c[n] = 1
    res = _lp()(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                bounds=[(None, None)] * n + [(0, None)], method="highs")
    assert res.status == 0, res.message
    return float(math.exp(res.fun))


# ---------------------------------------------------------- вывод
def ranking(x: np.ndarray, labels: Optional[List[str]] = None, eps: float = 1e-6) -> str:
    labels = labels or [f"A{i + 1}" for i in range(len(x))]
    idx = sorted(range(len(x)), key=lambda i: -x[i])
    out = labels[idx[0]]
    for a, b in zip(idx, idx[1:]):
        out += (" = " if approx_equal(x[a], x[b], eps) else " > ") + labels[b]
    return out


def _fmt(v) -> str:
    return " ".join(f"{float(t):.12g}" for t in np.atleast_1d(v))


def report(p, method: str = "all") -> List[str]:
    """Тот же «единый формат вывода», что у `tlc vectors`: строки `ключ числа...`."""
    out = [f"ahp {_fmt(normalize_max(solve_ahp(p.C, p.A)))}",
           f"gm {_fmt(normalize_max(solve_gm(p.C, p.A)))}"]
    methods = ["kio2020", "lca2026", "mo", "lo", "lmo"] if method == "all" else [method]
    for meth in methods:
        out.append(f"method {meth}")
        if meth == "kio2020":
            r = solve_kio2020(p.C, p.A)
            out.append(f"lambda {_fmt(r.lam)}")
            out += [f"w_best {_fmt(w)}" for w in r.best_weights]
            out += [f"w_worst {_fmt(w)}" for w in r.worst_weights]
            out += [f"mu {_fmt(x)}" for x in r.mu] + [f"nu {_fmt(x)}" for x in r.nu]
            out += [f"x_best {_fmt(x)}" for x in r.best_ratings]
            out += [f"x_worst {_fmt(x)}" for x in r.worst_ratings]
        elif meth == "lca2026":
            r = solve_lca2026(p.C, p.A)
            out.append(f"lambda {_fmt(r.lam)}")
            out += [f"w_best {_fmt(w)}" for w in r.best_weights]
            out.append(f"w_worst {_fmt(r.worst_weights)}")
            out += [f"mu {_fmt(x)}" for x in r.mu] + [f"nu {_fmt(r.nu)}"]
            out += [f"x_best {_fmt(x)}" for x in r.best_ratings]
            out.append(f"x_worst {_fmt(r.worst_rating)}")
        elif meth in ("mo", "lo", "lmo"):
            r = solve_multiobjective(p, meth)
            out += [f"theta {_fmt(t)}" for t in r.theta]
            out += [f"x_best {_fmt(x)}" for x in r.best]
            out.append(f"x_worst {_fmt(r.worst)}")
        else:
            raise ValueError(f"unknown method {meth}")
    return out
