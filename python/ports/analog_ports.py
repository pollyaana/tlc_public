"""Построчные переносы алгоритмов аналогов на Python + адаптер publicPC.

Назначение — запускать аналоги на ЕДИНОМ формате входа (data/*.txt) там, где их
родная сборка недоступна (Шешуков: GiNaC/CLN/Eigen через nix; Глушков: Qt/Eigen),
и печатать результат в ЕДИНОМ формате вывода (`ключ числа...`, как `tlc vectors`).
Переносы повторяют исходный код, включая его особенности (они отмечены «КАК В ОРИГИНАЛЕ»).

    python3 ports/analog_ports.py sheshukov  data/sheshukov_ex1.txt
    python3 ports/analog_ports.py glushkov   data/school_krivulin2026.txt [--original]
    python3 ports/analog_ports.py publicpc   data/task1_saaty_hu_p124.txt [--original]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tlcpy import krivulin as K  # noqa: E402
from tlcpy.unified import load  # noqa: E402

EPS = 1e-9


def fmt(key, v):
    v = np.asarray(v, float)
    return f"{key} " + " ".join(f"{t:.12g}" for t in np.atleast_1d(v))


def nmax(x):
    x = np.asarray(x, float)
    return x / x.max()


# ============================================================ Шешуков (ВКР 2021)
# app/main.cpp: MaxTimes — max-алгебра над GiNaC::ex; «+» = max, «*» = умножение.
def sh_spectral_radius(m):
    radius, mi = np.trace(m) if False else float(np.max(np.diag(m))), m.copy()  # m.trace() = ⊕ диагонали
    for i in range(2, m.shape[0] + 1):
        mi = K.mul(mi, m)
        radius = max(radius, float(np.max(np.diag(mi))) ** (1.0 / i))
    return radius


def sh_cleany(m):  # I ⊕ A ⊕ ... ⊕ A^{n-1}
    n = m.shape[0]
    res, ai = np.eye(n), m.copy()
    for _ in range(1, n):
        res = np.maximum(res, ai)
        ai = K.mul(ai, m)
    return res


def sh_residual(A, b):
    """Δ(A, b) = (A (b^- A)^-)^- b — невязка; = 1 ⇔ b ∈ span(A)."""
    bA = np.max((1 / b)[:, None] * A, axis=0)       # b^- A (строка)
    x = 1 / bA                                       # (b^- A)^-
    Ax = np.max(A * x[None, :], axis=1)              # A (b^- A)^-
    return float(np.max(b / Ax))                     # (A x)^- b


def sh_linearly_independent_system(A):
    """КАК В ОРИГИНАЛЕ: столбец удаляется, если невязка «== 1». В оригинале сравнение
    структурное (GiNaC::ex ==), здесь — с допуском EPS (иначе в double ничего бы не удалялось)."""
    res, cur = A.copy(), 0
    for _ in range(A.shape[1]):
        if res.shape[1] == 1:
            break
        without = np.delete(res, cur, axis=1)
        if abs(sh_residual(without, res[:, cur]) - 1) <= EPS:
            res = without
        else:
            cur += 1
    return res


def sh_best_coeffs(P):
    kc = [float(np.max(P[:, i]) * np.max(1 / P[:, i])) for i in range(P.shape[1])]
    mk = max(kc)
    out = []
    for k, v in enumerate(kc):
        if v == mk:                       # КАК В ОРИГИНАЛЕ: точное равенство
            inv = 1 / P[:, k]
            out += [(k, l) for l in range(len(inv)) if inv[l] == inv.max()]
    return out


def sh_best_block(P):
    W = []
    for k, l in sh_best_coeffs(P):
        Plk = np.zeros_like(P)
        Plk[l, k] = 1 / P[l, k]
        W.append(K.mul(P, np.maximum(np.eye(P.shape[1]), K.mul(Plk.T, P))))
    LI = sh_linearly_independent_system(np.hstack(W))
    LIn = LI / LI.max()
    # КАК В ОРИГИНАЛЕ: colwise().sum() в max-алгебре — это МАКСИМУМ столбца, а не сумма;
    # после деления на общий максимум выбирается столбец с наименьшим максимумом.
    idx = int(np.argmin(np.max(LIn, axis=0)))
    return LIn[:, idx] / LIn[:, idx].max()


def run_sheshukov(p):
    C, As = p.C, p.A
    out = ["method sheshukov"]
    lam = sh_spectral_radius(C)
    out.append(fmt("lambda", lam))
    Ca = C / lam
    w = sh_cleany(Ca)
    delta = float(np.max(w))                                    # 1^T w 1
    w1 = sh_cleany(np.maximum(1 / delta, Ca))
    liw1 = sh_linearly_independent_system(w1)
    liw1 = liw1 / liw1.max()
    worst_vector = np.max(liw1, axis=1)                         # rowwise().sum() = ⊕ столбцов
    D1 = K.weighted_sum(As, worst_vector)
    nu1 = sh_spectral_radius(D1)
    x1 = sh_cleany(D1 / nu1)
    LI_x1 = sh_linearly_independent_system(x1)
    if LI_x1.shape[1] == 1:
        xw = LI_x1[:, 0]
    else:
        d1 = float(np.max(x1))
        x1n = sh_cleany(np.maximum(1 / d1, D1 / nu1))
        L = sh_linearly_independent_system(x1n)
        L = L / L.max()
        xw = np.max(L, axis=1)
    P = sh_linearly_independent_system(w)
    w2 = sh_best_block(P) if P.shape[1] > 1 else P[:, 0]
    D2 = K.weighted_sum(As, w2)
    nu2 = sh_spectral_radius(D2)
    x2 = sh_cleany(D2 / nu2)
    LI_x2 = sh_linearly_independent_system(x2)
    xb = LI_x2[:, 0] if LI_x2.shape[1] == 1 else sh_best_block(LI_x2)
    out += [fmt("w_best", nmax(w2)), fmt("w_worst", nmax(worst_vector)),
            fmt("mu", nu2 * nmax(w2).max() / w2.max()), fmt("nu", nu1),
            fmt("x_best", nmax(xb)), fmt("x_worst", nmax(xw))]
    return out


# ============================================================ Глушков (2024)
def run_glushkov(p, original=False, fix10=True):
    """tropical_decision_method.cpp. original=True — без наших исправлений A1-7/A1-8
    (точное == в выборе столбцов, без удаления дубликатов)."""
    same = (lambda a, b: a == b) if original else (lambda a, b: abs(a - b) <= EPS * max(1, abs(a), abs(b)))

    def indices(D):
        idx, cur = [], 0.0
        for i in range(D.shape[1]):
            npd = float(D[:, i].max() * (1 / D[:, i]).max())
            if same(cur, npd):
                idx.append(i)
            elif cur < npd:
                idx = [i, i]          # КАК В ОРИГИНАЛЕ: индекс добавляется дважды
                cur = npd
        return idx

    def dedupe(v):
        if original:
            return v
        out = []
        for x in v:
            if not any(np.allclose(x, y, rtol=EPS, atol=0) for y in out):
                out.append(x)
        return out

    # FIX(A1-10): точное >= в operator>= (tropical.cpp); fix10=False — состояние v2 (как в прогоне results/)
    tol = 1.0 - EPS if (fix10 and not original) else 1.0

    def remove_dominating(v):
        while True:
            hit = next((i for i in range(len(v)) if len(v) > 1 and all(np.all(v[i] >= v[j] * tol) for j in range(len(v)))), None)
            if hit is None:
                return v
            v.pop(hit)

    def star(M):  # kleene_star из tropical.cpp
        n = M.shape[0]
        res, cur = np.maximum(np.eye(n), M), M.copy()
        for _ in range(1, n - 1):
            cur = K.mul(cur, M)
            res = np.maximum(res, cur)
        return res

    lam = sh_spectral_radius(p.C)
    D = star(p.C / lam)
    vs = remove_dominating(dedupe([D[:, i] / D[:, i].max() for i in indices(D)]))
    w = 1 / np.max(D, axis=0)
    best = []
    for v in vs:
        P = np.maximum(np.eye(p.n), K.weighted_sum(p.A, v))
        Q = star(P / sh_spectral_radius(P))
        best += remove_dominating(dedupe([Q[:, i] / Q[:, i].max() for i in indices(Q)]))
    best = dedupe(best)
    R = np.maximum(np.eye(p.n), K.weighted_sum(p.A, w))
    S = star(R / sh_spectral_radius(R))
    y = 1 / np.max(S, axis=0)
    out = ["method glushkov" + ("_original" if original else "")]
    out += [fmt("w_best", v) for v in vs] + [fmt("w_worst", nmax(w))]
    out += [fmt("x_best", x) for x in best] + [fmt("x_worst", nmax(y))]
    return out


# ============================================================ publicPC
def _publicpc(kind):
    root = os.path.join(HERE, "..", "..", "analogs", "publicPC")
    sys.path.insert(0, os.path.join(root, "shim"))
    spec = importlib.util.spec_from_file_location(f"ppc_{kind}", os.path.join(root, kind, "PairwiseComparison.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Pairwise_comparison


def run_publicpc(p, original=False):
    """publicPC — групповой метод: «эксперты» = матрицы A_k, веса экспертов α = веса критериев.
    Берём α = каждый наилучший вектор весов М1 (нормированный на сумму, как делает load_from_json)
    и строим тропический центр (best/worst) — это вектор рейтингов x для B = ⊕ α_k A_k."""
    cls = _publicpc("original" if original else "fixed")
    r = K.solve_kio2020(p.C, p.A)
    out = ["method publicpc" + ("_original" if original else "")]
    for key, ws in (("x_best", r.best_weights), ("x_worst", r.worst_weights)):
        for w in ws:
            pc = cls(center_method="tropical", tropical_mode="best" if key == "x_best" else "worst")
            pc.n, pc.m = p.n, p.m
            pc.individual_matrices = [a.copy() for a in p.A]
            pc.alpha_weights = list(np.asarray(w) / np.sum(w))
            with contextlib.redirect_stdout(io.StringIO()):
                Cm = pc.compute_center_matrix()
            out.append(fmt(key, nmax(Cm[:, 0])))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analog", choices=["sheshukov", "glushkov", "publicpc"])
    ap.add_argument("file")
    ap.add_argument("--original", action="store_true", help="без наших исправлений")
    ap.add_argument("--v2", action="store_true", help="Глушков: исправления A1-7, A1-8 без A1-10 (как в results/)")
    a = ap.parse_args(argv)
    p = load(a.file)
    if a.analog == "sheshukov":
        lines = run_sheshukov(p)
    elif a.analog == "glushkov":
        lines = run_glushkov(p, a.original, not a.v2)
    else:
        lines = run_publicpc(p, a.original)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
