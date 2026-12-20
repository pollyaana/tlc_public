#!/usr/bin/env python3
"""Таблица ранжирований (отчёт, табл. 9): МАИ, ГС, М1, М2, М3 на всех задачах data/*.txt.
    python3 scripts/rankings.py > results/rankings.md
"""
import glob, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from tlcpy import krivulin as K
from tlcpy.unified import load

print("| задача | МАИ | ГС | М1: наилучшие | М1: наихудшие | М2: x / y | М3: mo / lo / lmo |")
print("|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(ROOT, "data", "*.txt"))):
    p = load(f)
    rk = lambda x: K.ranking(x, p.labels or None)
    r1, r2 = K.solve_kio2020(p.C, p.A), K.solve_lca2026(p.C, p.A)
    m = {s: K.solve_multiobjective(p, s) for s in ("mo", "lo", "lmo")}
    uniq = lambda xs: "; ".join(sorted(set(rk(x) for x in xs)))
    print(f"| {os.path.basename(f)[:-4]} | {rk(K.solve_ahp(p.C, p.A))} | {rk(K.solve_gm(p.C, p.A))} | "
          f"{uniq(r1.best_ratings)} | {uniq(r1.worst_ratings)} | {uniq(r2.best_ratings)} / {rk(r2.worst_rating)} | "
          f"{' / '.join(rk(m[s].best[0]) for s in ('mo', 'lo', 'lmo'))} |")
