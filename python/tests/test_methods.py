"""Тесты эталонной Python-реализации методов Кривулина (tlcpy) и переносов аналогов.

  M  контрольные примеры из публикаций (data/expected/*.json) для М1, М2, М3, AHP, GM
  L  независимая проверка через линейное программирование (scipy/HiGHS) на случайных задачах
  I  инварианты (как в C++-фаззере): оптимальность, вложенность М2 ⊂ М1, кэш, перестановки
  F  единый формат входа: ошибки и предупреждения
  X  совпадение с C++-библиотекой tlc (если собрана) и переносов аналогов с их реальными прогонами
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "python", "ports"))
from tlcpy import krivulin as K  # noqa: E402
from tlcpy.unified import load, parse  # noqa: E402

DATA = os.path.join(ROOT, "data")
EXPECTED = sorted(glob.glob(os.path.join(DATA, "expected", "*.json")))
rng = np.random.default_rng(7)


def same_set(a, b, tol=1e-9):
    a = [x / x.max() for x in a]
    b = [np.asarray(y, float) / max(y) for y in b]
    return len(a) == len(b) and all(any(K.approx_equal(x, y, tol) for y in b) for x in a)


def rnd(n, kind=0):
    A = np.ones((n, n))
    for i in range(n):
        for j in range(i):
            v = float(rng.integers(1, 10)) if kind == 0 else float(np.exp(rng.uniform(-3, 3)))
            if rng.random() < .5:
                v = 1 / v
            A[i, j], A[j, i] = v, 1 / v
    return A


# --------------------------------------------------------------------- M
@pytest.mark.parametrize("ef", EXPECTED, ids=[os.path.basename(e)[:-5] for e in EXPECTED])
def test_M_control_examples(ef):
    exp = json.load(open(ef, encoding="utf-8"))
    p = load(os.path.join(DATA, os.path.basename(ef)[:-5] + ".txt"))
    tol = exp["tol"]
    if "kio2020" in exp:
        e, r = exp["kio2020"], K.solve_kio2020(p.C, p.A)
        if "lambda_" in e:
            assert K.approx_equal(r.lam, e["lambda_"], tol)
        for key, got in (("w_best", r.best_weights), ("w_worst", r.worst_weights),
                         ("x_best", r.best_ratings), ("x_worst", r.worst_ratings)):
            if key in e:
                assert same_set(got, e[key], tol), key
        for key, got in (("mu", r.mu), ("nu", r.nu)):
            for v in e.get(key, []):
                assert any(K.approx_equal(g, v, tol) for g in got), key
        if "rank_best" in e:
            assert all(K.ranking(x) == e["rank_best"] for x in r.best_ratings)
        for v in e.get("x_worst_contains", []):
            assert any(K.approx_equal(x, np.array(v) / max(v), tol) for x in r.worst_ratings)
    if "lca2026" in exp:
        e, r = exp["lca2026"], K.solve_lca2026(p.C, p.A)
        assert K.approx_equal(r.lam, e["lambda_"], tol)
        assert same_set(r.best_weights, e["w_best"], tol) and same_set([r.worst_weights], e["w_worst"], tol)
        assert same_set(r.best_ratings, e["x_best"], tol) and same_set([r.worst_rating], e["x_worst"], tol)
        assert K.approx_equal(r.mu, e["mu"], tol) and K.approx_equal(r.nu, e["nu"][0], tol)
    for mode in ("mo", "lo", "lmo"):
        if mode in exp:
            e, r = exp[mode], K.solve_multiobjective(p, mode)
            assert K.approx_equal(r.theta[:len(e["theta"])], e["theta"], tol)
            if "x_best" in e:
                assert same_set(r.best, e["x_best"], tol)
            assert same_set([r.worst], e["x_worst"], tol)
    if "ahp_rank" in exp:
        assert K.ranking(K.solve_ahp(p.C, p.A)) == exp["ahp_rank"]
    if "gm" in exp:
        g = K.solve_gm(p.C, p.A)
        g = g / g.max() if exp.get("gm_norm") == "max" else g
        assert K.approx_equal(g, exp["gm"], exp["gm_tol"])
    if "ahp" in exp:
        a = K.solve_ahp(p.C, p.A)
        assert K.approx_equal(a / a.sum(), exp["ahp"], exp["ahp_tol"])


def test_M_lmo_active_sets():
    p = load(os.path.join(DATA, "ijar2024_sec7.txt"))
    r = K.solve_multiobjective(p, "lmo")
    assert r.active[0] == [1, 2, 3] and r.active[1] == [1]
    v = K.solve_multiobjective(load(os.path.join(DATA, "vacation_saaty1977.txt")), "lmo")
    assert v.active[0] == [3, 4]  # в статье {1, 4} после перенумерации критериев по важности


# --------------------------------------------------------------------- L
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_L_lambda_and_extremal_ratios_by_lp(n):
    for _ in range(8):
        A = rnd(n, kind=_ % 2)
        lam = K.spectral_radius(A)
        assert K.approx_equal(lam, K.lp_lambda(A), 1e-7)
        s = K.solve_single(A)
        best = s.generators if s.unique else K.best_differentiating(s.generators)
        worst = s.generators if s.unique else K.worst_differentiating(A, lam)
        assert K.approx_equal(max(K.ratio(x) for x in best), K.lp_best_ratio(A, lam), 1e-6)
        assert K.approx_equal(min(K.ratio(x) for x in worst), K.lp_worst_ratio(A, lam), 1e-6)
        # М2: столбец звезды и (1^T S)^- дают те же экстремальные отношения
        assert K.approx_equal(K.ratio(K.best_columns(s.star)[0]), K.lp_best_ratio(A, lam), 1e-6)
        assert K.approx_equal(K.ratio(K.worst_greatest(s.star)), K.lp_worst_ratio(A, lam), 1e-6)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_L_theta_with_bounds(n):
    for _ in range(10):
        A = np.exp(rng.uniform(-2, 2, (n, n)))
        B = np.zeros((n, n))
        for _k in range(n):
            i, j = rng.integers(0, n, 2)
            if i < j:
                B[i, j] = rng.uniform(.3, 1)
        t = K.theta_constrained(A, K.kleene_star(B))
        assert K.approx_equal(t, K.theta_theorem3(A, B), 1e-9)
        assert K.approx_equal(t, K.lp_lambda(A, B), 1e-7)


# --------------------------------------------------------------------- I
def test_I_kernels_fast_equal_naive():
    for n in range(1, 10):
        A = rnd(n, 1)
        assert K.approx_equal(K.spectral_radius(A), K.spectral_radius_trace(A), 1e-10)
        N = A / K.spectral_radius(A)
        assert np.allclose(K.kleene_star(N), K.kleene_star_powers(N), rtol=1e-10)


@pytest.mark.parametrize("seed", range(30))
def test_I_pipeline_invariants(seed):
    g = np.random.default_rng(seed)
    m, n = int(g.integers(1, 6)), int(g.integers(2, 6))
    C, A = rnd(m, seed % 2), [rnd(n, seed % 2) for _ in range(m)]
    r1, r2 = K.solve_kio2020(C, A), K.solve_lca2026(C, A)
    for w in r2.best_weights:
        assert K.in_span(r1.best_weights, w)
    assert K.in_span(r1.worst_weights, r2.worst_weights)
    for w, mu in zip(r1.best_weights, r1.mu):
        B = K.weighted_sum(A, w)
        assert any(K.approx_equal(K.approximation_error(B, x), mu, 1e-8) for x in r1.best_ratings)
    R = K.weighted_sum(A, r2.worst_weights)
    assert K.approx_equal(K.approximation_error(R, r2.worst_rating), r2.nu, 1e-8)
    nc = K.solve_kio2020(C, A, cache=False)
    assert same_set(nc.best_ratings, r1.best_ratings) and same_set(nc.worst_ratings, r1.worst_ratings)
    assert r1.stats.kleene <= nc.stats.kleene
    perm = g.permutation(n)  # перестановка альтернатив переставляет ответ
    rp = K.solve_kio2020(C, [a[np.ix_(perm, perm)] for a in A])
    assert same_set(rp.best_ratings, [x[perm] for x in r1.best_ratings])


def test_I_cache_saves_kleene():
    p = load(os.path.join(DATA, "task1_saaty_hu_p124.txt"))
    a, b = K.solve_kio2020(p.C, p.A, cache=True), K.solve_kio2020(p.C, p.A, cache=False)
    assert a.stats.kleene < b.stats.kleene


# --------------------------------------------------------------------- F
@pytest.mark.parametrize("text, msg", [
    ("criteria 1\nalternatives 2\nA\n1 2 1/2", "end of file"),
    ("criteria 2\nalternatives 2\nA\n1 1 1 1", "expected 2"),
    ("criteria 1\nalternatives 2\nA\n1 -2 1 1", "positive"),
    ("criteria 1\nalternatives 2\nA\n1 x 1 1", "bad number"),
    ("criteria 1\nalternatives 2\nfoo", "unknown keyword"),
    ("criteria 1\nalternatives 2\nbound 1 1 2\nA\n1 1 1 1", "meaningless"),
    ("criteria 2\nalternatives 2\norder 1 1\n", "repeated"),
    ("alternatives 2\n", "required"),
])
def test_F_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse(text)


def test_F_defaults_and_warnings():
    p = parse("criteria 1\nalternatives 2\nA\n1 2\n1 1  # не обратная\n")
    assert np.allclose(p.C, 1) and any("no C" in w for w in p.warnings) and any("reciprocal" in w for w in p.warnings)
    q = parse("criteria 1\nalternatives 3\nlabels a b c\nbound 1 2 1/2\nA\n1 1 1 1 1 1 1 1 1")
    assert q.labels == ["a", "b", "c"] and q.bound_matrix()[0, 1] == .5


# --------------------------------------------------------------------- X
TLC = os.path.join(ROOT, "build", "tlc")


@pytest.mark.skipif(not os.path.exists(TLC), reason="C++ tlc не собрана")
@pytest.mark.parametrize("f", sorted(glob.glob(os.path.join(DATA, "*.txt"))), ids=os.path.basename)
def test_X_python_equals_cpp(f):
    cpp = subprocess.run([TLC, "vectors", f, "--method", "all"], capture_output=True, text=True).stdout
    py = "\n".join(K.report(load(f))) + "\n"
    a, b = cpp.split(), py.split()
    assert len(a) == len(b)
    for x, y in zip(a, b):
        try:
            assert K.approx_equal(float(x), float(y), 1e-9)
        except ValueError:
            assert x == y


USER = os.path.join(ROOT, "results", "user_run")


@pytest.mark.skipif(not os.path.isdir(USER), reason="нет результатов прогона C++-аналогов")
@pytest.mark.parametrize("name", ["task1_saaty_hu_p124", "task2_saaty_hu_p122", "job_saaty1977",
                                  "city_saaty2004", "belton_gear_1", "belton_gear_2"])
def test_X_glushkov_port_equals_real_cpp(name):
    """Перенос Глушкова (режим v2) совпадает с реальным прогоном его C++-кода (results/user_run)."""
    import analog_ports as P
    got = [l.split() for l in P.run_glushkov(load(os.path.join(DATA, name + ".txt")), fix10=False) if l.startswith("x_")]
    ref = [l.split() for l in open(os.path.join(USER, f"vectors_analog1_{name}.txt")) if l.startswith(("best", "worst"))]
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert g[0] == "x_" + r[0] and np.allclose([float(t) for t in g[1:]], [float(t) for t in r[1:]], rtol=1e-9)


def test_X_sheshukov_port_matches_thesis():
    import analog_ports as P
    out = {l.split()[0]: np.array([float(t) for t in l.split()[1:]]) for l in P.run_sheshukov(load(os.path.join(DATA, "sheshukov_ex1.txt")))[1:]}
    assert np.allclose(out["x_best"], [1 / np.sqrt(5), 1, .2])
    assert np.allclose(out["x_worst"] / out["x_worst"].sum(), [.3512, .4917, .1570], atol=1e-3)
    out3 = {l.split()[0]: np.array([float(t) for t in l.split()[1:]]) for l in P.run_sheshukov(load(os.path.join(DATA, "sheshukov_ex3.txt")))[1:]}
    assert np.allclose(out3["lambda"], (360 / 7) ** .2) and np.allclose(out3["nu"], (360 / 7) ** .1 * np.sqrt(27))
    assert np.allclose(out3["x_worst"], [(360 / 7) ** .1 * np.sqrt(27) / 9, 1, 1])


def test_X_sheshukov_selection_bug():
    """Выбор наилучшего вектора по «сумме» (в max-алгебре это max) даёт не тот вектор весов,
    что в статье 2026: x_best Шешукова не совпадает с опубликованным (1, .9292, .6194)."""
    import analog_ports as P
    out = {l.split()[0]: [float(t) for t in l.split()[1:]] for l in P.run_sheshukov(load(os.path.join(DATA, "school_krivulin2026.txt")))[1:]}
    assert not np.allclose(out["x_best"], [1, .9292, .6194], atol=1e-4)
    assert np.allclose(out["x_best"], [1, .8787, .5858], atol=1e-4)  # из множества наилучших М1 (другой w)


def test_X_glushkov_original_tie_bug():
    """Без FIX(A1-7) точное == теряет столбец с равным отношением: на задаче выбора школы
    оригинальный Глушков даёт не опубликованный наилучший вектор."""
    import analog_ports as P
    p = load(os.path.join(DATA, "school_krivulin2026.txt"))
    orig = [l for l in P.run_glushkov(p, original=True) if l.startswith("x_best")]
    fixed = [l for l in P.run_glushkov(p) if l.startswith("x_best")]
    assert len(orig) == 1 and "0.878746" in orig[0]
    assert len(fixed) == 1 and "0.929160" in fixed[0]


def test_X_publicpc_original_not_optimal():
    """Тропический центр оригинального publicPC (единичная диагональ при Σα = 1) не является
    решением задачи для B = ⊕ α_k A_k на задаче выбора школы; исправленный — является."""
    import analog_ports as P
    p = load(os.path.join(DATA, "school_krivulin2026.txt"))
    r = K.solve_kio2020(p.C, p.A)
    for original, ok in ((True, False), (False, True)):
        xs = [np.array([float(t) for t in l.split()[1:]]) for l in P.run_publicpc(p, original) if l.startswith("x_best")]
        good = [any(K.approx_equal(K.approximation_error(K.weighted_sum(p.A, w), x), mu, 1e-8)
                    for w, mu in zip(r.best_weights, r.mu)) for x in xs]
        assert all(good) == ok
