"""Compute every number used in the revised Paper 2 from the run outputs -> numbers.json
Usage: python compute.py <folder holding outputs_r9 ... outputs_r12, outputs_r3b, outputs_r3b_frozen> [output json]"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # paper2_common.py next to this script
import numpy as np, pandas as pd, paper2_common as pc
R = sys.argv[1]
DS = ["rice", "apple", "tomato", "cassava", "plantdoc"]
F = pd.read_csv(f"{R}/outputs_r12/all_runs_per_fold.csv")
S = pd.read_csv(f"{R}/outputs_r12/summary_all_runs.csv")
N = {n: len(pd.read_csv(f"{R}/outputs_r9/manifest_{n}.csv")) for n in DS}
out = {"summary": {}, "tests": {}}
for _, r in S.iterrows():
    out["summary"][f"{r.run}|{r.dataset}"] = {k: float(r[k]) for k in
        ["accuracy", "accuracy_sd", "balanced_accuracy", "balanced_accuracy_sd", "macro_f1", "macro_f1_sd"]} | {"n_seeds": int(r.n_seeds)}

def paired(b, a, n, metric="accuracy"):
    A = F[(F.run == a) & (F.dataset == n)].set_index(["seed", "fold"]); B = F[(F.run == b) & (F.dataset == n)].set_index(["seed", "fold"])
    j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
    if len(j) < 2: return None
    d = 100 * (j[metric + "_b"] - j[metric + "_a"])
    t = pc.corrected_ttest(d, N[n] * 0.8, j.n_test_a.mean())
    t = {k: float(v) for k, v in t.items()}
    t["per_seed"] = {int(k): round(float(v), 2) for k, v in d.groupby(level=0).mean().items()}
    return t

def family(name, items):
    res = [(key, paired(*args)) for key, args in items]
    res = [(k, t) for k, t in res if t]
    adj = pc.holm([t["p"] for _, t in res])
    for (k, t), p in zip(res, adj): t["p_holm"] = float(p); out["tests"][f"{name}|{k}"] = t

family("primary", [(n, ("L5", "L0", n)) for n in DS])
family("nested", [(n, ("L5", "A_nested", n)) for n in DS])
for m in ["balanced_accuracy", "macro_f1"]:
    family("primary_" + m, [(n, ("L5", "L0", n, m)) for n in DS])
STEPS = [("L1", "L0", "backbone"), ("L2", "L1", "resolution"), ("L3", "L2", "clahe"), ("L4", "L3", "head_aug"), ("L5", "L4", "finetune")]
family("ladder", [(f"{n}|{s}", (b, a, n)) for n in DS for b, a, s in STEPS])
family("best_frozen", [(n, ("L5", "L3", n)) for n in DS])
family("frozen_total", [(n, ("L3", "L0", n)) for n in DS])
family("leak", [(k, (k, "L0", "rice")) for k in ["contam_add", "contam_swap"]])
family("nested_vs_fixed", [(n, ("A_nested", "L0", n)) for n in DS])

# confirmatory
r = pd.read_csv(f"{R}/outputs_r11/results_per_fold.csv"); s17 = r[r.seed == 17]
pp = {}
for run, g in r.groupby("run"):
    sm = g.groupby("seed")[["accuracy", "balanced_accuracy", "macro_f1"]].mean()
    pp[run] = {m: float(100 * sm[m].mean()) for m in sm} | {m + "_sd": float(100 * (sm[m].std() if len(sm) > 1 else g[m].std())) for m in sm} | {"n_seeds": len(sm)}
out["pp2020"] = pp; out["pp2020_tests"] = {}
for a, b in [("B_finetuned", "A"), ("B_finetuned", "B_frozen"), ("B_frozen", "L3"), ("L3", "A"), ("B_finetuned", "L3")]:
    for m in ["accuracy", "balanced_accuracy", "macro_f1"]:
        piv = s17.pivot(index="fold", columns="run", values=m)
        t = pc.corrected_ttest(100 * (piv[a] - piv[b]), s17.n_train.mean(), s17.n_test.mean())
        out["pp2020_tests"][f"{a}-{b}|{m}"] = {k: float(v) for k, v in t.items()}
out["pp2020_train_min"] = {run: float(g.train_s.mean() / 60) for run, g in s17.groupby("run")}

# cost (seconds)
ext = pd.read_csv(f"{R}/outputs_r10/extraction_timing.csv"); cl = pd.read_csv(f"{R}/outputs_r10/clahe_timing.csv").set_index("dataset")
r10 = pd.read_csv(f"{R}/outputs_r10/results_per_fold.csv"); r3 = pd.read_csv(f"{R}/outputs_r3b/results_per_fold.csv")
fin = pd.read_csv(f"{R}/outputs_r10/final_model_cost.csv").set_index("dataset")
cost = {}
def ex(n, c):
    e = ext[(ext.dataset == n) & (ext.config == c)].iloc[0]; return float(e.load_preprocess_s + e.network_s)
aug = ext[ext.dataset == "rice_in_fold_augmentation"].set_index("config")
for n in DS:
    a = r10[(r10.run == "L0_A3_224_blur") & (r10.dataset == n)]; l3 = r10[(r10.run == "L3_CNX_384_clahe") & (r10.dataset == n)]
    an = r10[(r10.run == "A_nested") & (r10.dataset == n)]; b = r3[r3.dataset == n]
    cost[n] = dict(A_extract=ex(n, "A3_224_blur"), A_fit=float(a.fit_s.mean()), A_pred=float(a.predict_s.mean()),
                   A_nested_select=float(an.select_s.mean()), A_final_fit=float(fin.loc[n, "final_fit_s"]),
                   L3_extract=ex(n, "CNX_384_clahe"), L3_fit=float(l3.fit_s.mean()), clahe=float(cl.loc[n, "clahe_s_whole_dataset"]),
                   B_train=float(b.train_seconds.mean()), B_pred=float((b.infer_ms_per_image * b.n_test).mean() / 1000),
                   B_folds=int(len(b)), B_total=float(b.train_seconds.sum()),
                   A_fixed_total=ex(n, "A3_224_blur") + float(a.fit_s.sum() + a.predict_s.sum()),
                   A_nested_total=float(an.select_s.sum() + an.fit_s.sum()))
# two accounting conventions
for n, c in cost.items():
    nf_a = 15
    c["A_per_fold"] = c["A_extract"] + c["A_fit"] + c["A_pred"]
    c["L3_per_fold"] = c["L3_extract"] + c["clahe"] + c["L3_fit"]
    c["B_per_fold"] = c["clahe"] + c["B_train"] + c["B_pred"]
    c["A_standalone_sum"] = nf_a * c["A_per_fold"]; c["L3_standalone_sum"] = nf_a * c["L3_per_fold"]
    c["B_standalone_sum"] = c["B_folds"] * c["B_per_fold"]
    l3 = r10[(r10.run == "L3_CNX_384_clahe") & (r10.dataset == n)]
    c["A_campaign"] = c["A_fixed_total"]
    c["L3_campaign"] = c["L3_extract"] + c["clahe"] + float(l3.fit_s.sum() + l3.predict_s.sum())
    c["B_campaign"] = c["clahe"] + c["B_total"] + c["B_folds"] * c["B_pred"]
out["cost"] = cost
tot = {k: sum(c[k] for c in cost.values()) for k in ["A_standalone_sum", "L3_standalone_sum", "B_standalone_sum", "A_campaign", "L3_campaign", "B_campaign", "B_total", "A_nested_total"]}
out["cost_totals"] = tot
print({k: (round(v/60, 1) if not k.startswith("B") else round(v/3600, 2)) for k, v in tot.items()})
out["cost_extra"] = {"rice_aug_A_s": float(aug.loc["A3_224_blur", "augment_s"] if not np.isnan(aug.loc["A3_224_blur", "augment_s"]) else 0)}
# rice intervals and legacy
out["rice_intervals"] = pd.read_csv(f"{R}/outputs_r12/rice_intervals.csv").to_dict("records")
out["rice_legacy"] = float(100 * pd.read_csv(f"{R}/outputs_r10/rice_legacy.csv").accuracy.mean())
# nested choices
ch = pd.read_csv(f"{R}/outputs_r10/nested_choices.csv"); out["nested_choices"] = ch[ch.chosen].groupby(["dataset", "spec"]).size().to_dict()
out["nested_choices"] = {f"{k[0]}|{k[1]}": int(v) for k, v in out["nested_choices"].items()}
# integrity
sw = pd.read_csv(f"{R}/outputs_r9/dup_threshold_sweep.csv")
out["sweep"] = sw.to_dict("records")
out["manifest"] = pd.read_csv(f"{R}/outputs_r9/manifest_summary.csv").to_dict("records")
pdc = pd.read_csv(f"{R}/outputs_r9/plantdoc_official_split_check.csv")
out["plantdoc_identical"] = dict(pairs=len(pdc), cross_split=int(pdc.crosses_official_split.sum()),
                                 diff_label=int(pdc.different_label.sum()),
                                 cross_and_diff=int((pdc.crosses_official_split & pdc.different_label).sum()))
out["per_class"] = pd.read_csv(f"{R}/outputs_r12/per_class_s17.csv").to_dict("records")
ppf = pd.read_csv(f"{R}/outputs_r11/folds_pp2020.csv")
out["pp2020_integrity"] = dict(images=len(ppf), groups=int(ppf.group.nunique()),
    identical_files=int((ppf.groupby("sha256").size() - 1).clip(lower=0).sum()),
    near_pairs=5, cross_label=len(pd.read_csv(f"{R}/outputs_r11/cross_label_pairs.csv")),
    support=ppf.cls.value_counts().to_dict())
OUTP = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json")
json.dump(out, open(OUTP, "w"), indent=1, default=float)
# print the key ones
T = out["tests"]
for k in sorted(T):
    t = T[k]; print(f"{k:38s} {t['mean']:+7.2f} [{t['ci_lo']:+7.2f},{t['ci_hi']:+7.2f}] p={t['p']:.2g} pH={t['p_holm']:.2g} J={int(t['J'])}")
for k, t in out["pp2020_tests"].items(): print("PP", k, round(t["mean"], 2), round(t["ci_lo"], 2), round(t["ci_hi"], 2), f"{t['p']:.2g}")
print(json.dumps(out["pp2020"], indent=0)[:900]); print(out["pp2020_train_min"])
for n, c in cost.items():
    A = c["A_extract"] + c["A_fit"] + c["A_pred"] + (0); L3 = c["L3_extract"] + c["clahe"] + c["L3_fit"]; B = c["clahe"] + c["B_train"] + c["B_pred"]
    print(n, f"A {A/60:.1f} min  L3 {L3/60:.1f} min  B {B/60:.1f} min  B/A {B/A:.0f}x  B/L3 {B/L3:.0f}x  Afix_total {c['A_fixed_total']/60:.1f} min  Anest_total {c['A_nested_total']/60:.0f}  Btot {c['B_total']/3600:.1f} h")
print(out["plantdoc_identical"], out["rice_legacy"])
