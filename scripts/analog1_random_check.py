#!/usr/bin/env python3
"""Сравнение аналога 1 (оригинал) с tlc на N случайных задачах.

Считает:
  * dup      — в ответе аналога один и тот же наилучший вектор встречается несколько раз;
  * outside_best  — наилучший вектор аналога не лежит в множестве tlc;
  * outside_worst — наихудший вектор аналога не лежит в множестве tlc. Это НЕ ошибка: аналог берёт
                    один вектор весов (1^T S)^- — наибольший элемент наихудшего множества (6), а tlc —
                    его порождающие векторы; от другого вектора весов строится другая матрица D;
  * fixed    — (если задан --fixed) ответ оригинала отличается от версии с исправлениями,
               т.е. ошибка с точным сравнением '==' реально меняет результат.

usage: analog1_random_check.py --tlc build/tlc --analog build/analog1_cli [--fixed build/analog1_cli_fixed] [-n 300]
"""
import argparse, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(__file__))
from compare_vectors import close, in_span  # noqa: E402

def vectors(cmd, path):
    out = subprocess.run(cmd + ['vectors', path], capture_output=True, text=True, check=True).stdout
    d = {}
    for line in out.splitlines():
        p = line.split()
        if p and p[0] in ('best', 'worst'):
            d.setdefault(p[0], []).append([float(v) for v in p[1:]])
    return d

ap = argparse.ArgumentParser()
ap.add_argument('--tlc', required=True); ap.add_argument('--analog', required=True)
ap.add_argument('--fixed'); ap.add_argument('-n', type=int, default=300)
a = ap.parse_args()

dup = out_best = out_worst = differ = 0
with tempfile.TemporaryDirectory() as tmp:
    for i in range(a.n):
        n_alt, m_crit = 3 + i % 4, 3 + i % 3
        path = os.path.join(tmp, 'p.txt')
        with open(path, 'w') as f:
            subprocess.run([a.tlc, 'gen', str(n_alt), str(m_crit), '9', str(i)], stdout=f, check=True)
        t, o = vectors([a.tlc], path), vectors(a.analog.split(), path)
        best = o.get('best', [])
        if any(close(x, y, 1e-9) for k, x in enumerate(best) for y in best[k + 1:]):
            dup += 1
        if any(not in_span(t['best'], v) for v in o.get('best', [])):
            out_best += 1
        if any(not in_span(t['worst'], v) for v in o.get('worst', [])):
            out_worst += 1
        if a.fixed:
            fx = vectors(a.fixed.split(), path)
            uniq = []
            for x in best:
                if not any(close(x, y, 1e-9) for y in uniq): uniq.append(x)
            same = len(uniq) == len(fx.get('best', [])) and all(any(close(x, y, 1e-9) for y in fx['best']) for x in uniq)
            differ += not same

print(f'random problems: {a.n}')
print(f'  analog 1: duplicate best vectors in answer   : {dup} ({100 * dup / a.n:.1f}%)')
print(f'  analog 1: best vectors outside tlc set       : {out_best}')
print(f'  analog 1: worst vectors outside tlc set      : {out_worst} (different worst-weight choice, see docstring)')
if a.fixed:
    print(f"  analog 1: best set changed by '==' fix (A1-7): {differ} ({100 * differ / a.n:.1f}%)")
