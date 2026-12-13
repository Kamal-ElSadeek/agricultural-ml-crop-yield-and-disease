# all 63 method-model combinations per crop against persistence and damped trend; Holm over the 63 of each crop
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from r4_stats import preds, dm_hln, cluster, holm, CROPS, METHODS, D, OUT
MODELS = ["ExtraTrees", "GradientBoosting", "LightGBM", "PARC", "RandomForest", "SVR", "XGBoost"]
rows = []
for crop, slug in CROPS.items():
    dt = pd.read_csv(f"{D}/A_tuning/predictions/_baselines/DampedETS_{slug}_s0.csv")
    for m in METHODS:
        for mo in MODELS:
            q = preds(m, mo, slug).merge(dt[["country", "year", "y_pred"]].rename(columns={"y_pred": "dt"}), on=["country", "year"])
            e_m = (q.y_pred - q.y_true) ** 2; e_p = (q.persistence - q.y_true) ** 2; e_d = (q.dt - q.y_true) ** 2
            rows.append(dict(crop=crop, method=m, model=mo, ratio=np.sqrt(e_m.mean() / e_p.mean()), ratio_dt=np.sqrt(e_m.mean() / e_d.mean()),
                             p_dm=dm_hln((e_m - e_p).values), p_cl=cluster((e_m - e_p).values, q.country),
                             p_dm_dt=dm_hln((e_m - e_d).values), p_cl_dt=cluster((e_m - e_d).values, q.country)))
G = pd.DataFrame(rows)
for c in ["p_dm", "p_cl", "p_dm_dt", "p_cl_dt"]: G[c + "_holm"] = G.groupby("crop")[c].transform(holm)
G.to_csv(f"{OUT}/R4_all63_tests.csv", index=False)
for crop, g in G.groupby("crop", sort=False):
    b = g[g.ratio < 1]
    print(crop, "| ratio<1:", len(b), "| min holm p vs P (DM, cluster):", round(b.p_dm_holm.min(), 3), round(b.p_cl_holm.min(), 3),
          "| better than DT (ratio_dt<1):", (g.ratio_dt < 1).sum(), "min holm p vs DT:", round(g[g.ratio_dt < 1].p_dm_dt_holm.min(), 3) if (g.ratio_dt < 1).any() else None,
          "| sig worse than DT (DM holm<.05 & ratio_dt>1):", ((g.p_dm_dt_holm < .05) & (g.ratio_dt > 1)).sum(), "| sig worse than P:", ((g.p_dm_holm < .05) & (g.ratio > 1)).sum())
    print("   unadjusted p<.05 better than P:", ((g.p_dm < .05) & (g.ratio < 1)).sum(), ((g.p_cl < .05) & (g.ratio < 1)).sum(), "| min ratio", round(g.ratio.min(), 3))
