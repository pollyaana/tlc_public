#!/usr/bin/env python3
"""Генерирует data/expected/*.json — ОЖИДАЕМЫЕ значения контрольных примеров.

Все числа взяты из публикаций (формулы и таблицы статей), а не из нашей программы:
точные выражения записаны формулами, 4-значные значения — с допуском 1e-4.
"""
import json, math, os
s3, c = math.sqrt(3), lambda x: x ** (1 / 3)
out = {}
lam = 2 ** (2 / 3); mu = 2 * s3; nu = 2 ** (11 / 6)
out["task1_saaty_hu_p124"] = dict(
    source="Кривулин и др., КИО 2020 №2, §4.1 (Saaty, Hu 1998, с.124)", tol=1e-9,
    kio2020=dict(lambda_=lam, w_best=[[1, 1/(4*lam), .75, lam/4]], w_worst=[[1, 1/6, lam/2, 2/(3*lam)]],
                 mu=[mu], nu=[nu], x_best=[[mu/6, .5, 1, 3*mu/16], [mu/6, .5, mu/4, 1]],
                 x_worst=[[1, nu/4, nu/4, 1], [1, nu/4, 1, 1]]),
    ahp=[0.2423, 0.2485, 0.2535, 0.2557], ahp_tol=1e-4, ahp_norm="sum",
    gm=[0.8747, 0.8687, 1.1483, 1.1461], gm_tol=1e-4)
out["task2_saaty_hu_p122"] = dict(
    source="КИО 2020 №2, §4.2 (Saaty, Hu 1998, с.122)", tol=1e-9,
    kio2020=dict(lambda_=lam, w_best=[[1, .75, lam/4, 1/(4*lam)]], w_worst=[[1, lam/2, 2/(3*lam), 1/6]],
                 x_best=[[mu/6, 1, mu/6, .5], [mu/6, mu/4, 1, .5]], x_worst=[[1, nu/4, 1, nu/4], [1, 1, 1, nu/4]]))
l = 12 ** .25; m = math.sqrt(45*l/2)
out["job_saaty1977"] = dict(
    source="КИО 2020 №2, §5.1 (Saaty 1977, выбор места работы)", tol=1e-9,
    kio2020=dict(lambda_=l, mu=[m], x_best=[[1, 2*l/m, m/9]], x_worst=[[1, m/9, m/9], [1, m/7, m/9]],
                 w_best=[[l/2, l/2, l*l/4, 1/(3*l), 1/l, 1], [.5, l/2, l*l/4, 1/(3*l), 1/l, 1]],
                 w_worst=[[l/2, l/2, l*l/4, 3/(5*l), 1/l, 1], [l*l/5, l/2, l*l/4, 3/(5*l), 1/l, 1]]))
out["city_saaty2004"] = dict(
    source="КИО 2020 №2, §5.2 (место жительства); числа AHP и μ статьи не воспроизводятся — сверяются λ, GM и порядки",
    tol=1e-9, kio2020=dict(lambda_=(45/7) ** .25, rank_best="A1 > A3 > A2 > A4"),
    gm=[1.2652, 1.1051, 1.4876, 0.4808], gm_tol=1e-4, ahp_rank="A3 > A2 > A1 > A4")
out["belton_gear_1"] = dict(source="КИО 2020 №2, §6 (Belton, Gear 1983)", tol=1e-9,
    kio2020=dict(x_best=[[1, 1, 1/9]], x_worst=[[1, 1, 1]]), ahp_rank="A2 > A1 > A3")
out["belton_gear_2"] = dict(source="КИО 2020 №2, §6 (+ копия A2)", tol=1e-9,
    kio2020=dict(x_best=[[1, 1, 1/9, 1]], x_worst=[[1, 1, 1, 1]]), ahp_rank="A1 > A2 = A4 > A3")
out["school_krivulin2026"] = dict(source="Krivulin, arXiv:2601.17999 (2026), Numerical example", tol=1e-4,
    lca2026=dict(lambda_=2.5900, mu=[3.2287], nu=[3.4140],
                 w_best=[[1, .4472, .1287, .3861, .8633, .4472]], w_worst=[[1, .4472, .1655, .3861, .8633, .6475]],
                 x_best=[[1, .9292, .6194]], x_worst=[[1, .8787, 1]]),
    gm=[1, .9007, .8094], gm_tol=1e-4, gm_norm="max", ahp_rank="A2 > A1 > A3")
t3 = c(6); s8 = math.sqrt(8)
out["ijar2024_sec7"] = dict(source="Krivulin, IJAR 169 (2024) 109168, §7", tol=1e-9,
    mo=dict(theta=[3], x_best=[[1, 4/9, 1/3, 1/3]], x_worst=[[1, 1, .75, .75]]),
    lo=dict(theta=[3, 2, t3], x_best=[[1, t3/3, 1/(2*t3), 1/(2*t3)]], x_worst=[[1, t3/3, 1/(2*t3), 1/(2*t3)]]),
    lmo=dict(theta=[3, s8, 3*s8/4], x_best=[[1, .5, 1/s8, 1/s8]], x_worst=[[1, .75, .75*s8/4, .75*s8/4]]))
t1 = c(36)
v = [t1/4, 9/(4*t1), 1, .75]; v = [x/max(v) for x in v]
out["vacation_saaty1977"] = dict(source="Krivulin, IJAR 169 (2024), §8 (Saaty 1977, отпуск)", tol=1e-4,
    mo=dict(theta=[3*c(14)], x_best=[[1, .7778, .8298, .8034]], x_worst=[[1, .8298, .8298, .8034]]),
    lo=dict(theta=[t1, 28/3], x_worst=[v]),
    lmo=dict(theta=[3*c(14), 6], x_worst=[[1, .8298, .8298, .8034]]), ahp_rank="A1 > A3 > A4 > A2")
s5 = math.sqrt(5)
out["sheshukov_ex1"] = dict(source="Шешуков, ВКР СПбГУ 2021, пример (разобран вручную)", tol=1e-9,
    kio2020=dict(lambda_=1.0, mu=[s5], x_best=[[1/s5, 1, .2]]))
cc = (360/7) ** .2; n1 = (360/7) ** .1 * math.sqrt(27)
out["sheshukov_ex3"] = dict(source="Шешуков, ВКР СПбГУ 2021, пример 3 (6 критериев)", tol=1e-9,
    kio2020=dict(lambda_=cc, x_worst_contains=[[n1/9, 1, 1]]))
os.makedirs("data/expected", exist_ok=True)
for k, d in out.items():
    with open(f"data/expected/{k}.json", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
print(len(out), "files")
