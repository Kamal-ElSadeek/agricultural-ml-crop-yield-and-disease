"""Reproduce the statistics of Paper 2 from this archive (no images, no GPU, no Windows paths needed).

Run from the archive root:   python 12_reproduce/reproduce.py
Requires: Python 3.9+, numpy, pandas, scipy, opencv-python-headless (imported by 08_code/paper2_common.py).

Steps
 1. verify every file against SHA256SUMS.txt
 2. check every prediction file against its manifest (test rows of that seed/fold, labels)
 3. map the archive folders to the outputs_r* layout the scripts expect (folder _layout/, copies of the CSVs)
 4. run 11_third_review/release_extra/compute.py -> _layout/numbers_reproduced.json and compare it with
    11_third_review/numbers.json (every number in the manuscript and supplement)
 5. recompute the duplicate-threshold sensitivity (R14 logic, Holm in the main families) from the manifests and
    prediction files and compare it with 11_third_review/dup_sens_tests.csv
Exit code 0 when everything matches.
"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)   # zero-variance differences (identical folds) give t = nan; p is then nan and Holm treats it as 1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "08_code"))
import paper2_common as pc          # only pairs_within, corrected_ttest, holm are used; its Windows paths are ignored

ok = True
def report(name, good, detail=""):
    global ok; ok &= bool(good); print(f"[{'OK' if good else 'FAIL'}] {name} {detail}")

# 1 -------------------------------------------------------------------- checksums
bad = n = 0
for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
    h, p = line.split("  ", 1); n += 1
    bad += hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h
report("checksums", bad == 0, f"{n - bad}/{n} files")

# 2 -------------------------------------------------------------------- predictions vs manifests
DS = ["rice", "apple", "tomato", "cassava", "plantdoc"]
MAN = {d: pd.read_csv(ROOT / "01_manifest_and_duplicates" / f"manifest_{d}.csv") for d in DS}
SRC = {"L0": "03_A_ladder_nested_leakage/predictions/L0_A3_224_blur", "L1": "03_A_ladder_nested_leakage/predictions/L1_CNX_224_blur",
       "L2": "03_A_ladder_nested_leakage/predictions/L2_CNX_384_blur", "L3": "03_A_ladder_nested_leakage/predictions/L3_CNX_384_clahe",
       "L4": "05_B_frozen/predictions", "L5": "04_B_finetuned/predictions"}
PRED, mism = {}, 0
for run, d in SRC.items():
    for f in sorted((ROOT / d).glob("*.npz")):
        name, s, k = f.stem.rsplit("_", 2)
        if name not in MAN: continue
        seed, fold = int(s[1:]), int(k[1:]); z = np.load(f); m = MAN[name]
        te = np.where(m[f"test_fold_s{seed}"].values == fold)[0]
        cls = np.array(sorted(m.cls.unique())) if "cls" in m else np.array(sorted(m.label.unique()))
        lab = np.searchsorted(cls, (m.cls if "cls" in m else m.label).values)
        mism += (not np.array_equal(np.sort(z["idx"]), te)) or (not np.array_equal(z["y"], lab[z["idx"]]))
        PRED[(run, name, seed, fold)] = (z["idx"], z["y"], z["prob"].astype(np.float32).argmax(1))
report("benchmark predictions match manifest rows and labels", mism == 0, f"{len(PRED)} files, {mism} mismatches")

# 3 -------------------------------------------------------------------- layout for compute.py
LAY = ROOT / "_layout"
MAP = {"outputs_r9": "01_manifest_and_duplicates", "outputs_r11": "02_confirmatory_pp2020", "outputs_r10": "03_A_ladder_nested_leakage",
       "outputs_r3b": "04_B_finetuned", "outputs_r3b_frozen": "05_B_frozen", "outputs_r12": "06_statistics_tables_figures",
       "outputs_r13": "07_second_review_checks", "outputs_r14": "11_third_review"}
if LAY.exists(): shutil.rmtree(LAY)
for dst, src in MAP.items():
    (LAY / dst).mkdir(parents=True)
    for f in (ROOT / src).glob("*.*"):
        if f.is_file(): shutil.copy2(f, LAY / dst / f.name)
print("layout:", ", ".join(f"{k} <- {v}" for k, v in MAP.items()))

# 4 -------------------------------------------------------------------- numbers.json
env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONPATH=str(ROOT / "08_code") + os.pathsep + os.environ.get("PYTHONPATH", ""))
cmp_script = ROOT / "11_third_review" / "release_extra" / "compute.py"
outj = LAY / "numbers_reproduced.json"
subprocess.run([sys.executable, str(cmp_script), str(LAY), str(outj)], check=True, env=env, cwd=LAY, stdout=subprocess.DEVNULL)
new = json.load(open(outj)) if outj.exists() else None
ref = json.load(open(ROOT / "11_third_review" / "numbers.json"))
def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from flat(v, f"{p}[{i}]")
    else: yield p, x
if new is None:
    report("numbers.json reproduced", False, "compute.py wrote no numbers*.json")
else:
    R, N = dict(flat(ref)), dict(flat(new)); diff = 0
    for k, v in R.items():
        w = N.get(k)
        if isinstance(v, (int, float)) and isinstance(w, (int, float)):
            diff += not np.isclose(v, w, rtol=1e-9, atol=1e-9, equal_nan=True)
        else: diff += v != w
    report("numbers.json reproduced", diff == 0, f"{len(R)} values, {diff} differ")

# 5 -------------------------------------------------------------------- duplicate sensitivity (R14)
sens = []
for n in DS:
    m = MAN[n]; h = np.array([int(x, 16) for x in m.dhash], dtype=np.uint64)
    I, J, D, _, _ = pc.pairs_within(h, 12)
    for t in [5, 6, 8, 10, 12]:
        sel = D <= t; I_t, J_t = I[sel], J[sel]
        for seed in [17, 42, 1337]:
            col = m[f"test_fold_s{seed}"].values
            for k in range(5):
                te = np.where(col == k)[0]; in_te = np.zeros(len(m), bool); in_te[te] = True
                cross = in_te[I_t] != in_te[J_t]
                bad = np.unique(np.concatenate([I_t[cross & in_te[I_t]], J_t[cross & in_te[J_t]]]))
                keep = np.setdiff1d(te, bad)
                for run in SRC:
                    if (run, n, seed, k) in PRED:
                        idx, y, p = PRED[(run, n, seed, k)]; msk = np.isin(idx, keep)
                        sens.append(dict(dataset=n, threshold=t, run=run, seed=seed, fold=k,
                                         accuracy=float((p[msk] == y[msk]).mean()), n_test=int(msk.sum())))
sens = pd.DataFrame(sens)
STEPS = [("L1", "L0", "backbone"), ("L2", "L1", "resolution"), ("L3", "L2", "clahe"), ("L4", "L3", "head_aug"), ("L5", "L4", "finetune")]
FAM = {"primary": [(n, ("L5", "L0", n)) for n in DS], "ladder": [(f"{n}|{s}", (b, a, n)) for n in DS for b, a, s in STEPS],
       "frozen_total": [(n, ("L3", "L0", n)) for n in DS], "best_frozen": [(n, ("L5", "L3", n)) for n in DS]}
rows = []
for t in [5, 6, 8, 10, 12]:
    X = sens[sens.threshold == t]
    for fam, items in FAM.items():
        res = []
        for key, (b, a, n) in items:
            A = X[(X.run == a) & (X.dataset == n)].set_index(["seed", "fold"]); B = X[(X.run == b) & (X.dataset == n)].set_index(["seed", "fold"])
            j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
            if len(j) < 2: continue
            with np.errstate(all="ignore"):
                tt = pc.corrected_ttest(100 * (j.accuracy_b - j.accuracy_a), len(MAN[n]) * 0.8, j.n_test_a.mean())
            res.append(dict(threshold=t, family=fam, key=key, mean=tt["mean"], p=tt["p"]))
        for rr, ph in zip(res, pc.holm([x["p"] for x in res])): rr["p_holm"] = float(ph)
        rows += res
mine = pd.DataFrame(rows).set_index(["threshold", "family", "key"])
theirs = pd.read_csv(ROOT / "11_third_review" / "dup_sens_tests.csv").set_index(["threshold", "family", "key"])
j = mine.join(theirs, rsuffix="_ref", how="outer")
good = len(j) == len(theirs) and np.allclose(j["mean"], j["mean_ref"], atol=1e-9) and np.allclose(j["p_holm"], j["p_holm_ref"], atol=1e-9, equal_nan=True)
report("duplicate sensitivity (Table S14) reproduced", good, f"{len(mine)} rows vs {len(theirs)}")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)
