#!/usr/bin/env python3
"""Сверка результатов `tlc vectors` и `analog1_cli vectors`.
Для AHP/GM — поэлементное сравнение (векторы нормированы на max).
Для тропического метода аналог 1 реализует вариант Krivulin & Sergeev (2019):
наилучшие векторы — столбцы звезды Клини с наибольшим max/min, наихудший — один
вектор (1^T S)^-. tlc реализует формулы (4)-(12) КИО-2020 и выдаёт множества.
Поэтому для каждого вектора аналога проверяется: совпадает ли он с вектором tlc
или лежит в тропической линейной оболочке множества tlc (тот же класс решений).
usage: compare_vectors.py out_tlc.txt out_analog1.txt"""
import sys

def parse(path):
    d = {}
    for line in open(path, encoding='utf-8'):
        p = line.split()
        if p and p[0] in ('ahp', 'gm', 'best', 'worst'):
            d.setdefault(p[0], []).append([float(v) for v in p[1:]])
    return d

def close(x, y, tol):
    return len(x) == len(y) and all(abs(a - b) <= tol * max(1.0, abs(a), abs(b)) for a, b in zip(x, y))

def in_span(gens, b, tol=1e-6):
    """b ∈ span(gens) в max-алгебре: G (b^- G)^- == b."""
    y = [0.0] * len(b)
    for g in gens:
        x = min(bi / gi for bi, gi in zip(b, g) if gi > 0)
        y = [max(yi, gi * x) for yi, gi in zip(y, g)]
    return close(y, b, tol)

t, a = parse(sys.argv[1]), parse(sys.argv[2])
bad = 0
for k in ('ahp', 'gm'):
    ok = close(t[k][0], a[k][0], 1e-6)
    bad += not ok
    print(f'{k:5s} {"OK" if ok else "MISMATCH"}  tlc={[round(v, 4) for v in t[k][0]]}  analog1={[round(v, 4) for v in a[k][0]]}')
for k in ('best', 'worst'):
    for v in a.get(k, []):
        if any(close(v, w, 1e-6) for w in t[k]):
            st = 'same vector as tlc'
        elif in_span(t[k], v):
            st = 'in span of tlc set'
        else:
            st = 'NOT in tlc solution set'; bad += 1
        print(f'{k:5s} analog1 {[round(x, 4) for x in v]}: {st}')
    print(f'{k:5s} sizes: tlc={len(t[k])} analog1={len(a.get(k, []))}')
sys.exit(1 if bad else 0)
