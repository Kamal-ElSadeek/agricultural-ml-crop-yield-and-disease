# R4 statistics for crop-yield paper Section VI-J: selected model per search method, ratio to persistence and damped trend,
# both bootstrap intervals (from the R4 report), DM-HLN and country-cluster tests, Holm over the nine methods per crop.
import json, sys, glob, os
import numpy as np, pandas as pd
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else "data"; OUT = sys.argv[2] if len(sys.argv) > 2 else "out"; os.makedirs(OUT, exist_ok=True)
CROPS = {"Wheat": "wheat", "Maize": "maize", "Rice, paddy": "rice_paddy"}
METHODS = ["Grid", "Random", "TPE", "GP-BO", "Hyperband", "GA", "PSO", "DE", "CMA-ES"]
SEEDS = [17, 42, 1337]
def preds(method, model, slug):
    fs = [pd.read_csv(f"{D}/A_tuning/predictions/{method}/{model}_{slug}_s{s}.csv") for s in SEEDS]
    p = fs[0][["country", "year", "y_true", "persistence"]].copy(); p["y_pred"] = np.mean([f.y_pred.values for f in fs], axis=0); return p
def dm_hln(d):
    n = len(d); s = d.std(ddof=1)
    if s == 0: return 1.0
    t = d.mean() / (s / np.sqrt(n)) * np.sqrt((n - 1) / n); return 2 * stats.t.sf(abs(t), n - 1)
def cluster(d, g):
    m = pd.Series(d).groupby(np.asarray(g)).mean().values
    if m.std(ddof=1) == 0: return 1.0
    return stats.ttest_1samp(m, 0.0).pvalue
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
rows = []
for crop, slug in CROPS.items():
    sel = pd.read_csv(f"{D}/C_report/R4_selected_best_{slug}.csv")
    dt = pd.read_csv(f"{D}/A_tuning/predictions/_baselines/DampedETS_{slug}_s0.csv")
    for m in METHODS:
        r = sel[sel.method == m].iloc[0]; p = preds(m, r.model, slug)
        q = p.merge(dt[["country", "year", "y_pred"]].rename(columns={"y_pred": "dt"}), on=["country", "year"])
        assert len(q) == len(p)
        e_m = (q.y_pred - q.y_true) ** 2; e_p = (q.persistence - q.y_true) ** 2; e_d = (q.dt - q.y_true) ** 2
        rows.append(dict(crop=crop, method=m, model=r.model, inner=r.inner, n=len(q), n_countries=q.country.nunique(),
                         ratio=np.sqrt(e_m.mean() / e_p.mean()), ratio_report=r.ratio, lo_key=r.lo_key, hi_key=r.hi_key, lo_country=r.lo_country, hi_country=r.hi_country,
                         ratio_dt=np.sqrt(e_m.mean() / e_d.mean()), ratio_dt_report=r.ratio_vs_DT,
                         p_dm=dm_hln((e_m - e_p).values), p_cl=cluster((e_m - e_p).values, q.country),
                         p_dm_dt=dm_hln((e_m - e_d).values), p_cl_dt=cluster((e_m - e_d).values, q.country)))
T = pd.DataFrame(rows)
for c in ["p_dm", "p_cl", "p_dm_dt", "p_cl_dt"]: T[c + "_holm"] = T.groupby("crop")[c].transform(holm)
# intervals vs damped trend from the R4 report (R4_all.csv rows vs DampedETS)
A = pd.read_csv(f"{D}/C_report/R4_all.csv")
A = A[A.vs == "DampedETS"][["crop", "source", "model", "lo_key", "hi_key", "lo_country", "hi_country"]].rename(columns=lambda c: c + "_dt" if c.startswith(("lo", "hi")) else c)
T = T.merge(A, left_on=["crop", "method", "model"], right_on=["crop", "source", "model"], how="left").drop(columns="source")
T.to_csv(f"{OUT}/R4_selected_tests.csv", index=False)
# overall selection (lowest inner of all 63) and the long budget
L = pd.read_csv(f"{D}/C_report/R4_long_budget.csv"); L.to_csv(f"{OUT}/R4_long_budget.csv", index=False)
print(T[["crop", "method", "model", "inner", "ratio", "ratio_report", "lo_key", "hi_key", "lo_country", "hi_country", "p_dm_holm", "p_cl_holm", "ratio_dt", "p_cl_dt_holm", "p_dm_dt_holm"]].round(3).to_string())
