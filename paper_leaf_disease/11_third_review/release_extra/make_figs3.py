"""Figures for the revised Paper 2 (IEEE single column, 3.5 in)."""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; OUT = "/home/claude/paper3/"
J = json.load(open(OUT + "numbers.json"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
INK, MUTED, GRID = "#222222", "#6b6b66", "#e4e3de"
C = ["#2a78d6", "#eb6834", "#1baf7a"]          # validated categorical slots 1-3
MK = ["o", "s", "^"]
LV = ["L0", "L1", "L2", "L3", "L4", "L5"]

def series(run_map, ds):
    y, e, one = [], [], []
    for lv in LV:
        key = run_map.get(lv)
        s = J["summary"].get(f"{key}|{ds}") if key else None
        if ds == "pp2020" and key:
            s = J["pp2020"].get(key)
        if s is None: y.append(np.nan); e.append(0); one.append(False); continue
        y.append(s["accuracy"]); e.append(s["accuracy_sd"]); one.append(s["n_seeds"] == 1)
    return np.array(y), np.array(e), np.array(one)

STD = {lv: lv for lv in LV}
PP = {"L0": "A", "L3": "L3", "L4": "B_frozen", "L5": "B_finetuned"}
panels = [("Laboratory images", [("Rice", "rice", STD), ("Apple", "apple", STD), ("Tomato", "tomato", STD)], (60, 102)),
          ("Field images", [("Cassava", "cassava", STD), ("PlantDoc", "plantdoc", STD),
                            ("Plant Pathology 2020*", "pp2020", PP)], (55, 100))]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15), sharey=False)
for ax, (title, sets, yl) in zip(axes, panels):
    for i, (lab, ds, rm) in enumerate(sets):
        y, e, one = series(rm, ds); x = np.arange(6) + (i - 1) * 0.09; ok = ~np.isnan(y)
        ax.plot(x[ok], y[ok], "-", color=C[i], lw=1.1, zorder=2)
        ax.errorbar(x[ok], y[ok], yerr=e[ok], fmt="none", ecolor=C[i], elinewidth=0.7, capsize=1.5, zorder=2)
        for xi, yi, o in zip(x[ok], y[ok], one[ok]):
            ax.plot(xi, yi, MK[i], ms=3.8, mfc="white" if o else C[i], mec=C[i], mew=0.9, zorder=3)
        ax.plot([], [], "-" + MK[i], color=C[i], ms=3.8, lw=1.1, label=lab)
    ax.set_title(title, fontsize=7.5, color=INK, pad=3)
    ax.set_xticks(range(6)); ax.set_xticklabels(LV, fontsize=6.5); ax.set_ylim(*yl); ax.set_xlim(-0.35, 5.35)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=6.5, colors=INK); ax.legend(frameon=False, fontsize=5.8,
                                                         loc="lower left" if title.startswith("Lab") else "lower right",
                                                         handlelength=1.6, borderaxespad=0.2)
axes[0].set_ylabel("accuracy (%)", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.8); fig.savefig(OUT + "fig1_ladder.png", dpi=400); plt.close(fig)

# ---- Fig. 2: cassava confusion matrices, A vs B, seed 17, row-normalised, counts in cells
cls = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0))
for ax, run, ttl in zip(axes, ["L0", "L5"], ["A (L0)", "B (L5)"]):
    cm = pd.read_csv(f"{R}/outputs_r12/cm_cassava_{run}_s17.csv", index_col=0).loc[cls, cls].values
    nrm = cm / cm.sum(1, keepdims=True)
    ax.imshow(nrm, vmin=0, vmax=1, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=4.6,
                    color="white" if nrm[i, j] > 0.55 else INK)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(cls, rotation=45, ha="right", fontsize=5.5); ax.set_yticklabels(cls if run == "L0" else [], fontsize=5.5)
    bacc = J["summary"][f"{run}|cassava"]["balanced_accuracy"] if run == "L0" else None
    ax.set_title(ttl, fontsize=7, pad=2); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_ylabel("true class", fontsize=6); [a.set_xlabel("predicted", fontsize=6) for a in axes]
fig.tight_layout(pad=0.3, w_pad=0.4); fig.savefig(OUT + "fig2_cm_cassava.png", dpi=400, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
print("figures written")
