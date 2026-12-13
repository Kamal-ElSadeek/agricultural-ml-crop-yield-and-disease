# Fig. 5: test and inner RMSE ratio to persistence against the number of evaluations (stage L of R4)
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1]; OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 6.5, "axes.linewidth": 0.6, "svg.fonttype": "path"})
L = pd.read_csv(f"{D}/C_report/R4_long_budget.csv"); L = L[L.vs == "Persistence"]
A = pd.read_csv(f"{D}/C_report/R4_all.csv"); dt = A[(A.model == "DampedETS") & (A.vs == "Persistence")].set_index("crop").ratio
COL = {"TPE": "#1f4e79", "GP-BO": "#c55a11", "DE": "#548235", "CMA-ES": "#7f7f7f"}; MK = {"TPE": "o", "GP-BO": "s", "DE": "^", "CMA-ES": "D"}
crops = [("Wheat", "Wheat"), ("Maize", "Maize"), ("Rice, paddy", "Rice")]
fig, axs = plt.subplots(1, 3, figsize=(3.45, 2.25), sharey=True)
for ax, (crop, lab) in zip(axs, crops):
    s = L[L.crop == crop]
    for m, g in s.groupby("method"):
        g = g.sort_values("k")
        ax.plot(g.k, g.ratio, color=COL[m], marker=MK[m], ms=2.4, lw=0.9, label=m)
        ax.plot(g.k, g.inner, color=COL[m], ls=(0, (2, 1.5)), lw=0.7)
    ax.axhline(1, color="black", lw=0.6); ax.axhline(dt[crop], color="black", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xticks([30, 60, 100, 300]); ax.set_xticklabels(["30", "60", "100", "300"]); ax.minorticks_off()
    ax.set_title(f"{lab} ({s.model.iloc[0].replace('GradientBoosting', 'GB')})", fontsize=6.5, pad=2)
    ax.tick_params(length=2, width=0.5, pad=1.5); ax.set_ylim(0.5, 1.35)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("RMSE ratio to persistence"); axs[1].set_xlabel("Evaluations")
h, l = axs[0].get_legend_handles_labels()
from matplotlib.lines import Line2D
h += [Line2D([], [], color="black", lw=0.9), Line2D([], [], color="black", lw=0.7, ls=(0, (2, 1.5))), Line2D([], [], color="black", lw=0.8, ls=":")]
l += ["test ratio", "inner ratio", "damped trend (test)"]
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=5.6, handlelength=1.6, columnspacing=0.8, handletextpad=0.4, bbox_to_anchor=(0.53, 1.01))
fig.subplots_adjust(left=0.13, right=0.96, bottom=0.17, top=0.76, wspace=0.12)
fig.savefig(f"{OUT}/fig5_budget.svg"); fig.savefig(f"{OUT}/fig5_budget.png", dpi=300)
