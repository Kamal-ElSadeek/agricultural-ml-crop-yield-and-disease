"""Duplicate-threshold sensitivity: corrected paired tests per threshold from dup_sensitivity_per_fold.csv."""
import sys, json
sys.path.insert(0, "/home/claude/rev")
import pandas as pd, paper2_common as pc
D = pd.read_csv(sys.argv[1])
N = {"rice": 120, "apple": 3171, "tomato": 18160, "cassava": 21397, "plantdoc": 2570}
CMP = {"primary": ("L5", "L0"), "l3_vs_b": ("L5", "L3"), "backbone": ("L1", "L0"), "finetune": ("L5", "L4"), "head": ("L4", "L3")}
rows = []
for th in sorted(D.threshold.unique()):
    for c, (b, a) in CMP.items():
        res = []
        for n in N:
            X = D[(D.dataset == n) & (D.threshold == th)]
            A = X[X.run == a].set_index(["seed", "fold"]); B = X[X.run == b].set_index(["seed", "fold"])
            j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
            if len(j) < 2: continue
            t = pc.corrected_ttest(100 * (j.accuracy_b - j.accuracy_a), N[n] * 0.8, j.n_test_a.mean())
            res.append(dict(threshold=int(th), comparison=c, dataset=n, J=len(j), n_test=int(j.n_test_a.sum()),
                            mean=t["mean"], ci_lo=t["ci_lo"], ci_hi=t["ci_hi"], p=t["p"]))
        for r, ph in zip(res, pc.holm([r["p"] for r in res])): r["p_holm"] = float(ph)
        rows += res
out = pd.DataFrame(rows); out.to_csv(sys.argv[2], index=False); print(out.round(3).to_string())
