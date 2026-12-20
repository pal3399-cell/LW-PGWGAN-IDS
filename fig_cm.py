"""Row-normalised confusion matrices of LW-PGWGAN-IDS (Proposed Work), primary split, summed over ten seeds.
Writes figures/final_cm_a.pdf (IoT-23, UNSW-NB15) and figures/final_cm_b.pdf (ToN-IoT, Edge-IIoTset)."""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
E = "."; P = sys.argv[1] if len(sys.argv) > 1 else "./build"
S = [42, 123, 456, 789, 1024, 2027, 3037, 4049, 5059, 6067]
N = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "edge": "Edge-IIoTset"}
plt.rcParams.update({"font.family": "DejaVu Sans"})
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff", "#dbe8f6", "#8fb8e0", "#3b82c4", "#1b4f8a"])

def panel(ax, ds):
    c = sum(np.array(json.load(open(f"{E}/v4/primary/v31/main_{ds}_{s}.json"))["run"]["cm"], float) for s in S)
    cl = [str(x) for x in np.load(f"{E}/cache_v4/{ds}.npz", allow_pickle=True)["classes"]]
    r = 100 * c / c.sum(1, keepdims=True); k = len(cl)
    ax.imshow(r, cmap=CMAP, vmin=0, vmax=100)
    fs = 12.5 if k <= 6 else (11 if k <= 10 else 9.5)
    for i in range(k):
        for j in range(k):
            v = r[i, j]
            if v >= 0.5 or i == j:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fs, color="white" if v > 55 else "#222222",
                        fontweight="bold" if i == j else "normal")
    n = (c.sum(1) / len(S)).astype(int)
    ax.set_xticks(range(k)); ax.set_xticklabels(cl, rotation=50, ha="right", fontsize=fs + 0.5)
    ax.set_yticks(range(k)); ax.set_yticklabels([f"{a} ({b})" for a, b in zip(cl, n)], fontsize=fs + 0.5)
    ax.set_xticks(np.arange(-.5, k), minor=True); ax.set_yticks(np.arange(-.5, k), minor=True)
    ax.grid(which="minor", color="#e6e6e6", lw=0.6); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Predicted class", fontsize=fs + 1.5); ax.set_ylabel("True class (test records per seed)", fontsize=fs + 1.5)
    return r, cl

out = {}
for ds, size in [("iot23", (5.6, 4.9)), ("ton", (6.8, 6.0)), ("unsw", (8.4, 6.9)), ("edge", (11, 8.6))]:
    fig, ax = plt.subplots(figsize=size)
    r, cl = panel(ax, ds); out[ds] = {"classes": cl, "row_pct": r.round(2).tolist()}
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.03); cb.set_label("% of the true class", fontsize=12); cb.ax.tick_params(labelsize=11)
    fig.savefig(f"{P}/figures/final_cm_{ds}.pdf", bbox_inches="tight"); plt.close(fig)
json.dump(out, open(f"{E}/cm_summary.json", "w"))
for ds in out:  # largest off-diagonal entries, for the text
    r = np.array(out[ds]["row_pct"]); np.fill_diagonal(r, 0); cl = out[ds]["classes"]
    top = np.dstack(np.unravel_index(np.argsort(-r.ravel())[:4], r.shape))[0]
    print(N[ds], [(cl[i], cl[j], round(r[i, j], 1)) for i, j in top])
