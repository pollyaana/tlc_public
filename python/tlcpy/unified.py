"""Чтение единого формата входных данных (тот же, что у C++-библиотеки tlc).

Формат (комментарии с '#', порядок ключевых слов свободный)::

    name task1
    criteria 4            # m
    alternatives 4        # n
    labels S Q D C        # (необяз.) имена альтернатив
    order 4 3 2 5 1       # (необяз.) приоритет критериев, 1-based (для lo/lmo)
    C                     # (необяз.) m*m чисел; без C берётся 11^T
    1 4 2 2 ...
    A                     # n*n чисел, повторяется m раз
    ...
    bound 3 4 1           # (необяз., повторяемо) x_3 >= 1 * x_4

Числа: целые, десятичные, дроби ``num/den`` (хранятся точно, ``fractions.Fraction``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Problem:
    name: str = ""
    C: Optional[np.ndarray] = None            # m x m
    A: List[np.ndarray] = field(default_factory=list)   # m матриц n x n
    labels: List[str] = field(default_factory=list)
    order: List[int] = field(default_factory=list)       # 0-based
    bounds: List[Tuple[int, int, float]] = field(default_factory=list)  # (i, j, b), 0-based
    exact_C: Optional[list] = None            # те же числа как Fraction (для точных аналогов)
    exact_A: List[list] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def m(self) -> int:
        return len(self.A)

    @property
    def n(self) -> int:
        return self.A[0].shape[0] if self.A else 0

    def bound_matrix(self) -> np.ndarray:
        """Матрица B ограничений Bx <= x (b_ij > 0 означает x_i >= b_ij x_j)."""
        B = np.zeros((self.n, self.n))
        for i, j, b in self.bounds:
            B[i, j] = max(B[i, j], b)
        return B


def _number(tok: str) -> Fraction:
    try:
        v = Fraction(tok)
    except (ValueError, ZeroDivisionError) as e:
        raise ValueError(f"unified: bad number '{tok}'") from e
    if v <= 0:
        raise ValueError(f"unified: entries must be positive, got '{tok}'")
    return v


def parse(text: str) -> Problem:
    toks: List[str] = []
    for line in text.splitlines():
        line = line.split('#', 1)[0]
        toks.extend(line.split())
    p = Problem()
    m = n = 0
    pos = 0

    def take(k: int) -> List[str]:
        nonlocal pos
        if pos + k > len(toks):
            raise ValueError("unified: unexpected end of file")
        out = toks[pos:pos + k]
        pos += k
        return out

    def index(limit: int, what: str) -> int:
        v = int(take(1)[0])
        if not 1 <= v <= limit:
            raise ValueError(f"unified: index in '{what}' out of range 1..{limit}")
        return v - 1

    while pos < len(toks):
        kw = take(1)[0]
        if kw == "name":
            p.name = take(1)[0]
        elif kw == "criteria":
            m = int(take(1)[0])
        elif kw == "alternatives":
            n = int(take(1)[0])
        elif kw == "labels":
            if not n:
                raise ValueError("unified: 'alternatives' must precede labels")
            p.labels = take(n)
        elif kw == "order":
            if not m:
                raise ValueError("unified: 'criteria' must precede order")
            p.order = [index(m, "order") for _ in range(m)]
            if len(set(p.order)) != m:
                raise ValueError("unified: criterion repeated in 'order'")
        elif kw == "C":
            if not m:
                raise ValueError("unified: 'criteria' must precede C")
            p.exact_C = [[_number(t) for t in take(m)] for _ in range(m)]
        elif kw == "A":
            if not n:
                raise ValueError("unified: 'alternatives' must precede A")
            p.exact_A.append([[_number(t) for t in take(n)] for _ in range(n)])
        elif kw == "bound":
            i = index(n, "bound")
            j = index(n, "bound")
            if i == j:
                raise ValueError("unified: 'bound i i' is meaningless")
            p.bounds.append((i, j, float(_number(take(1)[0]))))
        else:
            raise ValueError(f"unified: unknown keyword '{kw}'")

    if not m or not n:
        raise ValueError("unified: 'criteria' and 'alternatives' are required")
    if len(p.exact_A) != m:
        raise ValueError(f"unified: expected {m} matrices A, got {len(p.exact_A)}")
    if p.exact_C is None:
        p.exact_C = [[Fraction(1)] * m for _ in range(m)]
        p.warnings.append("no C: criteria are compared as equal (11^T)")
    p.C = np.array(p.exact_C, dtype=float)
    p.A = [np.array(a, dtype=float) for a in p.exact_A]
    for k, a in enumerate([p.C] + p.A):
        if not np.allclose(a * a.T, 1.0, rtol=1e-9):
            p.warnings.append(f"matrix {'C' if k == 0 else 'A%d' % k} is not reciprocal")
    return p


def load(path: str) -> Problem:
    with open(path, encoding="utf-8") as f:
        return parse(f.read())
