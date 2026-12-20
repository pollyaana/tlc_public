"""python -m tlcpy <файл> [--method kio2020|lca2026|mo|lo|lmo|all] [--lp]

Печатает результат в едином формате вывода (как `tlc vectors`). С --lp добавляет
независимую проверку λ и отношений max/min через линейное программирование.
"""
import argparse
import sys

from . import krivulin as K
from .unified import load


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tlcpy")
    ap.add_argument("file")
    ap.add_argument("--method", default="all")
    ap.add_argument("--lp", action="store_true", help="проверка через ЛП (scipy)")
    a = ap.parse_args(argv)
    p = load(a.file)
    for w in p.warnings:
        print(f"# warning: {w}", file=sys.stderr)
    print("\n".join(K.report(p, a.method)))
    if a.lp:
        r = K.solve_kio2020(p.C, p.A)
        print(f"lp_lambda {K.lp_lambda(p.C):.12g}  (tropical {r.lam:.12g})")
        import numpy as np
        for w, mu in zip(r.best_weights, r.mu):
            s = K.solve_single(K.weighted_sum(p.A, w))
            xs = s.generators if s.unique else K.best_differentiating(s.generators)
            B = K.weighted_sum(p.A, w)
            print(f"lp_best_ratio {K.lp_best_ratio(B, mu):.12g}  (tropical {max(K.ratio(x) for x in xs):.12g})")
        for w, nu in zip(r.worst_weights, r.nu):
            D = K.weighted_sum(p.A, w)
            s = K.solve_single(D)
            xs = s.generators if s.unique else K.worst_differentiating(D, nu)
            print(f"lp_worst_ratio {K.lp_worst_ratio(D, nu):.12g}  (tropical {min(K.ratio(x) for x in xs):.12g})")
        if p.bounds:
            Am = np.max(np.stack(p.A), axis=0)
            print(f"lp_theta_mo {K.lp_lambda(Am, p.bound_matrix()):.12g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
