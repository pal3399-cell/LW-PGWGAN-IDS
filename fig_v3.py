"""Figures for the proposed LW-PGWGAN-IDS (results_v31 / results_v32 / results_sota / results_v2).
Usage: python fig_v3.py <manuscript folder>   -> writes figures/prop_*.pdf"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"; F = f"{OUT}/figures"; os.makedirs(F, exist_ok=True)
E = "."; S = [42, 123, 456, 789, 1024]
DS = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "edge": "Edge-IIoTset"}
J = lambda p: json.load(open(p))
# validated categorical palette (fixed order); the proposed method also carries a hatch (secondary encoding)
C = {"xgboost": "#257de0", "lightgbm": "#f47230", "base+dist": "#00b894", "v2": "#f2a600", "abl": "#ee7fac", "v3": "#6a4ce2"}
LAB = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "base+dist": "Ensemble + distance rule", "v2": "LW-PGWGAN-IDS (intermediate design)",
       "v3": "LW-PGWGAN-IDS (Proposed Work)", "v3det": "Proposed detector only", "xgboost+tuned": "XGBoost + selected rule",
       "lightgbm+tuned": "LightGBM + selected rule", "boost+tuned": "Proposed detector, no generated unknowns"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555", "grid.color": "#e3e3e3"})


def closed(ds, k):
    if k == "v3": return np.array([J(f"{E}/results_v31/main_{ds}_{s}.json")["run"]["f1"] for s in S])
    if k == "v2": return np.array([J(f"{E}/results_v2/main_{ds}_{s}.json")["run"]["f1"] for s in S])
    return np.array([J(f"{E}/results_sota/{ds}_{s}.json")["main"][k]["f1"] for s in S])


def zero(ds, k, m):
    if k == "v3": return np.array([J(f"{E}/results_v32/zero_{ds}_{s}.json")["runs"]["v3"][m] for s in S])
    if k in ("v2", "base+dist"): return np.array([J(f"{E}/results_v2/zero_{ds}_{s}.json")["runs"][k][m] for s in S])
    if k.endswith("+tuned"): return np.array([J(f"{E}/results_v31/zeroabl_{ds}_{s}.json")["runs"][k][m] for s in S])
    return np.array([J(f"{E}/results_sota/{ds}_{s}.json")["zero"][k][m] for s in S])


def bars(ax, keys, get, colors, zoom=True, labels=True):
    mu = np.array([get(k).mean() for k in keys]); sd = np.array([get(k).std(ddof=1) for k in keys])
    for i, k in enumerate(keys):
        ax.bar(i, mu[i], 0.72, yerr=sd[i], color=colors[i], capsize=3, edgecolor="white", linewidth=2,
               hatch="//" if k == "v3" else None, error_kw=dict(ecolor="#444444", lw=1))
        if labels: ax.text(i, mu[i] + sd[i], f"{mu[i]:.2f}" if zoom else f"{mu[i]:.1f}", ha="center", va="bottom", fontsize=9, color="#333333")
    if zoom:
        lo, hi = (mu - sd).min(), (mu + sd).max(); pad = max(hi - lo, 0.2)
        ax.set_ylim(lo - 0.6 * pad, hi + 0.45 * pad)
    ax.set_xticks([]); ax.grid(axis="y", alpha=1); ax.set_axisbelow(True)


def legend(fig, keys, colors, ncol=2, y=0.0):
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=c, hatch="//" if k == "v3" else None, edgecolor="white") for k, c in zip(keys, colors)],
               [LAB[k] for k in keys], loc="lower center", ncol=ncol, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, y))


# 1. closed-world macro-F1
keys = ["xgboost", "lightgbm", "v2", "v3"]; cols = [C[k] for k in keys]
fig, axs = plt.subplots(2, 2, figsize=(10, 8.4));
for ax, ds in zip(axs.ravel(), DS):
    bars(ax, keys, lambda k: closed(ds, k), cols); ax.set_title(DS[ds], fontsize=13); ax.set_ylabel("Macro-F1 (%)")
legend(fig, keys, cols); fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{F}/prop_closed.pdf"); plt.close(fig)

# 2. zero-day open-set and unseen F1, grouped by dataset
keys = ["xgboost", "lightgbm", "base+dist", "v2", "v3"]; cols = [C[k] for k in keys]
fig, axs = plt.subplots(2, 1, figsize=(10, 8.6))
for ax, (m, t) in zip(axs, [("f1_open", "(a) Open-set macro-F1 (%)"), ("f1_unseen", "(b) F1 on unseen attacks (%)")]):
    w = 0.16
    for j, k in enumerate(keys):
        mu = [zero(ds, k, m).mean() for ds in DS]; sd = [zero(ds, k, m).std(ddof=1) for ds in DS]
        x = np.arange(len(DS)) + (j - 2) * w
        ax.bar(x, mu, w, yerr=sd, color=cols[j], edgecolor="white", linewidth=1.5, capsize=2, hatch="//" if k == "v3" else None,
               error_kw=dict(ecolor="#444444", lw=0.8))
        if k == "v3":
            for xi, v in zip(x, mu): ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=9, color="#333333")
    ax.set_xticks(range(len(DS))); ax.set_xticklabels(DS.values(), fontsize=11); ax.set_title(t, fontsize=12, loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_ylim(0, 105)
legend(fig, keys, cols, ncol=3); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{F}/prop_zero.pdf"); plt.close(fig)

# 3. ablation of the zero-day rule selection
keys = ["xgboost", "xgboost+tuned", "lightgbm+tuned", "boost+tuned", "v3"]
cols = [C["xgboost"], "#84b9f3", "#f9a77c", C["abl"], C["v3"]]
fig, axs = plt.subplots(2, 2, figsize=(10, 8.4))
for ax, ds in zip(axs.ravel(), DS):
    bars(ax, keys, lambda k: zero(ds, k, "f1_open"), cols, zoom=False); ax.set_title(DS[ds], fontsize=13)
    lo = min(zero(ds, k, "f1_open").mean() for k in keys); ax.set_ylim(max(0, lo - 12), 100 if lo > 60 else lo + 25)
    ax.set_ylabel("Open-set macro-F1 (%)")
LAB2 = dict(LAB); LAB2["xgboost"] = "XGBoost (fixed confidence rule)"
from matplotlib.patches import Patch
fig.legend([Patch(facecolor=c, hatch="//" if k == "v3" else None, edgecolor="white") for k, c in zip(keys, cols)], [LAB2[k] for k in keys],
           loc="lower center", ncol=2, frameon=False, fontsize=10.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{F}/prop_ablation.pdf"); plt.close(fig)

# 4. per-seed paired differences against the stronger boosting detector
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (t, get, base) in zip(axs, [("(a) Closed world: $\\Delta$ macro-F1 (pp)", lambda ds, k: closed(ds, k), None),
                                    ("(b) Zero day: $\\Delta$ open-set macro-F1 (pp)", lambda ds, k: zero(ds, k, "f1_open"), None)]):
    for i, ds in enumerate(DS):
        b = max(["xgboost", "lightgbm"], key=lambda k: get(ds, k).mean()); d = get(ds, "v3") - get(ds, b)
        ax.scatter(d, np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)), s=55, color=C["v3"], edgecolor="white", linewidth=1.5, zorder=3)
        ax.plot([d.mean()] * 2, [i - 0.3, i + 0.3], color="#333333", lw=2, zorder=4)
        ax.text(0.02, i + 0.4, f"mean {d.mean():+.2f}", fontsize=9.5, color="#333333", ha="left", va="center", transform=ax.get_yaxis_transform())
    ax.axvline(0, color="#888888", lw=1, ls="--"); ax.set_yticks(range(len(DS))); ax.set_yticklabels(DS.values()); ax.set_ylim(-0.6, len(DS) - 0.4)
    ax.set_title(t, fontsize=12, loc="left"); ax.grid(axis="x"); ax.set_axisbelow(True); ax.invert_yaxis()
axs[1].set_yticklabels([])
fig.text(0.5, 0.01, "Each dot is one seed: LW-PGWGAN-IDS (Proposed Work) minus the stronger of XGBoost and LightGBM; bar = mean.",
         ha="center", fontsize=10, color="#333333")
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{F}/prop_paired.pdf"); plt.close(fig)

# 5. false-alarm rate vs macro-F1 (closed world), one panel per dataset
fig, axs = plt.subplots(2, 2, figsize=(10, 8.2))
keys = ["xgboost", "lightgbm", "v2", "v3"]; mk = {"xgboost": "o", "lightgbm": "s", "v2": "^", "v3": "D"}
def cm(ds, k, m):
    if k == "v3": return np.array([J(f"{E}/results_v31/main_{ds}_{s}.json")["run"][m] for s in S])
    if k == "v2": return np.array([J(f"{E}/results_v2/main_{ds}_{s}.json")["run"][m] for s in S])
    return np.array([J(f"{E}/results_sota/{ds}_{s}.json")["main"][k][m] for s in S])
for ax, ds in zip(axs.ravel(), DS):
    for k in keys:
        ax.scatter(cm(ds, k, "far").mean(), cm(ds, k, "f1").mean(), s=110, marker=mk[k], color=C[k], edgecolor="white", linewidth=2, zorder=3,
                   label=LAB[k])
    ax.set_title(DS[ds], fontsize=13); ax.set_xlabel("False-alarm rate (%)"); ax.set_ylabel("Macro-F1 (%)"); ax.grid(); ax.set_axisbelow(True)
    ax.margins(0.25)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=10.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{F}/prop_far.pdf"); plt.close(fig)

# 6. published comparison on ToN-IoT (replicated split)
r = J(f"{E}/results_v31/published_ton_42.json")
names = ["LightGBM\n(reported, authors' features)", "LightGBM\n(our features)", "XGBoost\n(our features)", "LW-PGWGAN-IDS\n(Proposed Work)"]
vals = [96.94, r["lightgbm"]["f1"], r["xgboost"]["f1"], r["v3"]["f1"]]; cols = ["#9c9c9c", C["lightgbm"], C["xgboost"], C["v3"]]
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, (v, c) in enumerate(zip(vals, cols)):
    ax.bar(i, v, 0.6, color=c, edgecolor="white", linewidth=2, hatch="//" if i == 3 else None)
    ax.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=10, color="#333333")
ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=10); ax.set_ylim(94.5, 97.5); ax.set_ylabel("Macro-F1 (%)")
ax.grid(axis="y"); ax.set_axisbelow(True)
ax.set_title("ToN-IoT, split of Shaikhanova et al. (80/20, full file, duplicates kept)", fontsize=12, loc="left")
fig.tight_layout(); fig.savefig(f"{F}/prop_published.pdf"); plt.close(fig)
print("figures written to", F)
