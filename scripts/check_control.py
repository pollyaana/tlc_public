#!/usr/bin/env python3
"""Контрольные примеры: вход -> ожидаемый выход (из публикаций) -> фактический результат.

Запускает все реализации на всех задачах data/*.txt, для которых есть
data/expected/<задача>.json, и сравнивает. Результат:
  results/control/control_examples.md   — таблица для отчёта
  results/control/control_examples.csv  — то же в CSV
  results/control/raw/<реализация>__<задача>.txt — сырой вывод (единый формат)

    python3 scripts/check_control.py [--tlc build/tlc] [--user-results results/user_run]

Статусы:  OK — совпадает с публикацией;  ⊂ — выдано подмножество ожидаемого множества
(аналог возвращает один вектор из нескольких);  ∈span — вектор лежит в тропической
оболочке ожидаемых (допустимое решение, но не образующий);  НЕТ — не совпадает;
— — реализация эту величину не вычисляет.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
from tlcpy import krivulin as K  # noqa: E402


def parse_output(text):
    """Единый формат вывода -> {секция: {ключ: [значения...]}}; ahp/gm — в секции ''."""
    out, sec = {"": {}}, ""
    for line in text.splitlines():
        t = line.split()
        if not t or t[0].startswith("#") or t[0].startswith("lp_"):
            continue
        if t[0] == "method":
            sec = t[1]
            out.setdefault(sec, {})
            continue
        key = {"best": "x_best", "worst": "x_worst"}.get(t[0], t[0])
        out[sec].setdefault(key, []).append(np.array([float(v) for v in t[1:]]))
    return out


def run(cmd):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {r.stderr.strip()}")
    return r.stdout


def implementations(tlc, user_dir):
    py = [sys.executable]
    port = py + [os.path.join("python", "ports", "analog_ports.py")]
    impls = [
        ("tlc (C++)", lambda f: run([tlc, "vectors", f, "--method", "all"])),
        ("tlcpy (Python)", lambda f: run(py + ["-m", "tlcpy", f])),
        ("Глушков (перенос, испр.)", lambda f: run(port + ["glushkov", f])),
        ("Глушков (перенос, ориг.)", lambda f: run(port + ["glushkov", f, "--original"])),
        ("Шешуков (перенос)", lambda f: run(port + ["sheshukov", f])),
        ("publicPC (испр.)", lambda f: run(port + ["publicpc", f])),
        ("publicPC (ориг.)", lambda f: run(port + ["publicpc", f, "--original"])),
    ]
    if user_dir and os.path.isdir(user_dir):
        def glushkov_cpp(f):
            name = os.path.splitext(os.path.basename(f))[0]
            p = os.path.join(user_dir, f"vectors_analog1_{name}.txt")
            if not os.path.exists(p):
                return None
            return "method glushkov\n" + open(p, encoding="utf-8").read()

        def tkachenko_cpp(f):
            name = os.path.splitext(os.path.basename(f))[0]
            p = os.path.join(user_dir, f"kernels_analog2A_{name}.txt")
            if not os.path.exists(p):
                return None
            for line in open(p, encoding="utf-8"):
                if line.startswith("C: lambda ="):
                    return "method tkachenko\nlambda " + line.split("=")[1]
            return None
        impls += [("Глушков C++ (прогон, v2)", glushkov_cpp), ("Ткаченко C++ (прогон, ядра)", tkachenko_cpp)]
    return impls


def section_for(impl, exp):
    """Какую часть ожидаемого сравнивать с какой секцией вывода."""
    if impl.startswith("Глушков"):
        sec = "glushkov" if "ориг" not in impl else "glushkov_original"
        return [(b, sec) for b in ("lca2026", "kio2020") if b in exp][:1]
    if impl.startswith("Шешуков"):
        return [("kio2020", "sheshukov")] if "kio2020" in exp else []
    if impl.startswith("publicPC"):
        return [("kio2020", "publicpc" if "ориг" not in impl else "publicpc_original")] if "kio2020" in exp else []
    if impl.startswith("Ткаченко"):
        return [(b, "tkachenko") for b in ("kio2020", "lca2026") if b in exp and "lambda_" in exp[b]][:1]
    return [(b, b) for b in ("kio2020", "lca2026", "mo", "lo", "lmo") if b in exp]


SLUGS = {"Глушков": "glushkov", "Шешуков": "sheshukov", "Ткаченко": "tkachenko", "перенос": "port",
         "испр.": "fixed", "ориг.": "orig", "прогон": "run", "ядра": "kernels"}


def slug(s):
    for k, v in SLUGS.items():
        s = s.replace(k, v)
    return "_".join("".join(c if c.isalnum() else " " for c in s).split())


def fmtv(v):
    return "(" + ", ".join(f"{x:.4f}" for x in v) + ")"


def compare_set(expected, actual, tol, full):
    exp = [np.asarray(e, float) / max(e) for e in expected]
    act = [a / a.max() for a in actual]
    hit = [any(K.approx_equal(a, e, tol) for e in exp) for a in act]
    if all(hit):
        if len(act) == len(exp) and all(any(K.approx_equal(a, e, tol) for a in act) for e in exp):
            return "OK"
        return "⊂" if not full else "НЕТ"
    if all(h or K.in_span(exp, a, max(tol, 1e-9)) for h, a in zip(hit, act)):
        return "∈span"
    return "НЕТ"


def check_block(exp_block, out_sec, tol, full, ref=None):
    rows = []
    for key, ev in exp_block.items():
        if key == "rank_best":
            xs = out_sec.get("x_best", [])
            st = "OK" if xs and all(K.ranking(x) == ev for x in xs) else ("—" if not xs else "НЕТ")
            rows.append(("порядок x_best", ev, "; ".join(K.ranking(x) for x in xs) or "—", st))
            continue
        if key == "x_worst_contains":
            xs = out_sec.get("x_worst", [])
            ok = any(K.approx_equal(x / x.max(), np.array(ev[0]) / max(ev[0]), tol) for x in xs)
            st = "OK" if ok else ("—" if not xs else "НЕТ")
            if st == "НЕТ" and ref is not None and all(any(K.approx_equal(x / x.max(), y, 1e-9) for y in ref) for x in xs):
                st = "⊂"  # другой вектор из полного множества наихудших решений М1
            rows.append(("x_worst ∋", fmtv(ev[0]), "; ".join(fmtv(x) for x in xs) or "—", st))
            continue
        name = "lambda" if key == "lambda_" else key
        act = out_sec.get(name)
        if act is None:
            rows.append((name, "", "—", "—"))
            continue
        if name in ("lambda", "mu", "nu", "theta"):
            ev_l = [ev] if not isinstance(ev, list) else ev
            vals = [float(a[0]) for a in act]
            if name == "theta":
                st = "OK" if len(vals) >= len(ev_l) and all(K.approx_equal(a, e, tol) for a, e in zip(vals, ev_l)) else "НЕТ"
            else:
                st = "OK" if all(any(K.approx_equal(v, e, tol) for v in vals) for e in ev_l) else "НЕТ"
            rows.append((name, ", ".join(f"{e:.6g}" for e in ev_l), ", ".join(f"{v:.6g}" for v in vals), st))
        else:
            st = compare_set(ev, act, tol, full)
            rows.append((name, "; ".join(fmtv(np.array(e) / max(e)) for e in ev), "; ".join(fmtv(a / a.max()) for a in act), st))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tlc", default=os.path.join(ROOT, "build", "tlc"))
    ap.add_argument("--user-results", default=os.path.join(ROOT, "results", "user_run"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "control"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    table = []
    for ef in sorted(glob.glob(os.path.join(ROOT, "data", "expected", "*.json"))):
        task = os.path.splitext(os.path.basename(ef))[0]
        exp = json.load(open(ef, encoding="utf-8"))
        f = os.path.join("data", task + ".txt")
        tol = exp.get("tol", 1e-9)
        for impl, fn in implementations(a.tlc, a.user_results):
            text = fn(f)
            if text is None:
                continue
            with open(os.path.join(a.out, "raw", f"{slug(impl)}__{task}.txt"), "w", encoding="utf-8") as fo:
                fo.write(text)
            out = parse_output(text)
            full = impl.startswith("tlc")
            for eb, sec in section_for(impl, exp):
                if sec not in out:
                    continue
                ref = K.solve_kio2020(*_load_cg(f)).worst_ratings
                for r in check_block(exp[eb], out[sec], tol, full and eb == sec, ref):
                    if r[3] != "—":  # величины, которых реализация не выдаёт, в таблицу не попадают
                        table.append((task, impl, eb, *r))
            if impl.startswith("tlc"):  # классические методы
                for meth in ("ahp", "gm"):
                    if meth in exp and meth in out[""]:
                        x = out[""][meth][0]
                        e = np.array(exp[meth])
                        y = x / x.sum() if exp.get(meth + "_norm") == "sum" else (x / x.max() if exp.get(meth + "_norm") == "max" else x)
                        if exp.get(meth + "_norm") is None and meth == "gm":  # статьи КИО: GM без нормировки
                            y = K.solve_gm(*_load_cg(f))
                        st = "OK" if K.approx_equal(y, e, exp.get(meth + "_tol", tol)) else "НЕТ"
                        table.append((task, impl, meth.upper(), meth, fmtv(e), fmtv(y), st))
                    if meth + "_rank" in exp and meth in out[""]:
                        rk = K.ranking(out[""][meth][0])
                        table.append((task, impl, meth.upper(), "порядок", exp[meth + "_rank"], rk,
                                      "OK" if rk == exp[meth + "_rank"] else "НЕТ"))
    with open(os.path.join(a.out, "control_examples.csv"), "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["задача", "реализация", "метод", "величина", "ожидается", "получено", "статус"])
        w.writerows(table)
    with open(os.path.join(a.out, "control_examples.md"), "w", encoding="utf-8") as fo:
        fo.write("| задача | реализация | метод | величина | ожидается (публикация) | получено | статус |\n|---|---|---|---|---|---|---|\n")
        for r in table:
            fo.write("| " + " | ".join(str(c) for c in r) + " |\n")
    summ = {}
    for r in table:
        summ.setdefault(r[1], {}).setdefault(r[6], 0)
        summ[r[1]][r[6]] += 1
    for k, v in summ.items():
        print(f"{k:32s} " + "  ".join(f"{s}:{n}" for s, n in sorted(v.items())))
    bad = [r for r in table if r[1].startswith("tlc") and r[6] != "OK"]
    for r in bad:
        print("FAIL", r)
    return 1 if bad else 0


def _load_cg(f):
    from tlcpy.unified import load
    p = load(os.path.join(ROOT, f))
    return p.C, p.A


if __name__ == "__main__":
    sys.exit(main())
