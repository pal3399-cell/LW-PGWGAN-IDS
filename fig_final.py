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
       "v3": "LW-PGWGAN-IDS (Proposed Work)", "v3det": "Proposed detector only", "xgboost+tuned": "XGBoost + pseudo-zero-day rule",
       "lightgbm+tuned": "LightGBM + pseudo-zero-day rule", "boost+tuned": "Proposed, no generated unknowns"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555", "grid.color": "#e3e3e3"})


import importlib.util
_spec = importlib.util.spec_from_file_location("rf", f"{E}/report_final.py"); RF = importlib.util.module_from_spec(_spec)
sys.argv = [sys.argv[0], "/tmp/_rf_unused"]; _spec.loader.exec_module(RF); sys.argv = [sys.argv[0], OUT]
ST = os.environ.get("SETTING", "primary")
closed = lambda ds, k, m="f1": RF.closed(ST, ds, k, m)
zero = lambda ds, k, m: RF.zero(ST, ds, k, m)


def bars(ax, keys, get, colors, zoom=True, labels=True):
    mu = np.array([get(k).mean() for k in keys]); sd = np.array([get(k).std(ddof=1) for k in keys])
    for i, k in enumerate(keys):
        ax.bar(i, mu[i], 0.72, yerr=sd[i] if np.isfinite(sd[i]) else 0, color=colors[i], capsize=3, edgecolor="white", linewidth=2,
               hatch="//" if k == "v3" else None, error_kw=dict(ecolor="#444444", lw=1))
    sd = np.nan_to_num(sd)
    if zoom:
        lo, hi = (mu - sd).min(), (mu + sd).max(); pad = max(hi - lo, 0.2)
        ax.set_ylim(lo - 0.6 * pad, hi + 0.55 * pad)
    y0, y1 = ax.get_ylim()
    for i in range(len(keys)):
        if labels: ax.text(i, mu[i] + sd[i] + 0.025 * (y1 - y0), f"{mu[i]:.2f}" if zoom else f"{mu[i]:.1f}", ha="center", va="bottom",
                           fontsize=9.5, color="#333333")
    ax.set_xticks([]); ax.grid(axis="y", alpha=1); ax.set_axisbelow(True)


def legend(fig, keys, colors, ncol=2, y=0.0):
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=c, hatch="//" if k == "v3" else None, edgecolor="white") for k, c in zip(keys, colors)],
               [LAB[k] for k in keys], loc="lower center", ncol=ncol, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, y))


# 1. closed-world macro-F1
keys = ["xgboost", "lightgbm", "v3"]; cols = [C[k] for k in keys]
fig, axs = plt.subplots(2, 2, figsize=(10, 8.4));
for ax, ds in zip(axs.ravel(), DS):
    bars(ax, keys, lambda k: closed(ds, k), cols); ax.set_title(DS[ds], fontsize=13); ax.set_ylabel("Macro-F1 (%)")
legend(fig, keys, cols); fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{F}/final_closed_{ST}.pdf"); plt.close(fig)
if ST == "large": print("large-sample figure written"); sys.exit(0)

# 2. zero-day open-set and unseen F1, grouped by dataset
keys = ["xgboost", "lightgbm", "xgboost+tuned", "v3"]; cols = [C["xgboost"], C["lightgbm"], "#84b9f3", C["v3"]]
fig, axs = plt.subplots(2, 1, figsize=(10, 8.6))
for ax, (m, t) in zip(axs, [("f1_open", "(a) Open-set macro-F1 (%)"), ("f1_unseen", "(b) F1 on unseen attacks (%)")]):
    w = 0.2
    for j, k in enumerate(keys):
        mu = [zero(ds, k, m).mean() for ds in DS]; sd = [zero(ds, k, m).std(ddof=1) for ds in DS]
        x = np.arange(len(DS)) + (j - 1.5) * w
        ax.bar(x, mu, w, yerr=sd, color=cols[j], edgecolor="white", linewidth=1.5, capsize=2, hatch="//" if k == "v3" else None,
               error_kw=dict(ecolor="#444444", lw=0.8))
        if k == "v3":
            for xi, v, e in zip(x, mu, np.nan_to_num(sd)): ax.text(xi, v + e + 2, f"{v:.1f}", ha="center", fontsize=9, color="#333333")
    ax.set_xticks(range(len(DS))); ax.set_xticklabels(DS.values(), fontsize=11); ax.set_title(t, fontsize=12, loc="left")
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_ylim(0, 105)
legend(fig, keys, cols, ncol=2); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{F}/final_zero_{ST}.pdf"); plt.close(fig)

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
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f"{F}/final_ablation_{ST}.pdf"); plt.close(fig)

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
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{F}/final_paired_{ST}.pdf"); plt.close(fig)

# 5. false-alarm rate vs macro-F1 (closed world), one panel per dataset
fig, axs = plt.subplots(2, 2, figsize=(10, 8.2))
keys = ["xgboost", "lightgbm", "v3"]; mk = {"xgboost": "o", "lightgbm": "s", "v3": "D"}
def cm(ds, k, m): return closed(ds, k, m)
for ax, ds in zip(axs.ravel(), DS):
    for k in keys:
        ax.scatter(cm(ds, k, "far").mean(), cm(ds, k, "f1").mean(), s=110, marker=mk[k], color=C[k], edgecolor="white", linewidth=2, zorder=3,
                   label=LAB[k])
    ax.set_title(DS[ds], fontsize=13); ax.set_xlabel("False-alarm rate (%)"); ax.set_ylabel("Macro-F1 (%)"); ax.grid(); ax.set_axisbelow(True)
    ax.margins(0.25)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=10.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{F}/final_far_{ST}.pdf"); plt.close(fig)

# 6. published protocols (3 seeds) + tcp.options leakage evidence
def pub(ds, m): return np.array([J(f"{E}/v4/published/{ds}_{s}.json")[m]["f1"] for s in (42, 123, 456)])
L = J(f"{E}/leak_tcpoptions.json")
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
panels = [("ton", "ToN-IoT: protocol of Shaikhanova et al.", 96.94, "Reported\n(Shaikhanova)", (95.8, 97.5)),
          ("edge", "Edge-IIoTset: protocol of Alzighaibi et al.", 83.42, "Reported\n(Alzighaibi)", (70, 87))]
for ax, (ds, title, rep, rlab, yl) in zip(axs, panels):
    names = [rlab, "LightGBM", "XGBoost", "LW-PGWGAN-IDS\n(Proposed Work)"]
    vals = [rep] + [pub(ds, m).mean() for m in ("lightgbm", "xgboost", "v3")]
    errs = [0] + [pub(ds, m).std(ddof=1) for m in ("lightgbm", "xgboost", "v3")]
    cols = ["#9c9c9c", C["lightgbm"], C["xgboost"], C["v3"]]
    if ds == "edge":
        names.append("XGBoost +\ntcp.options (leaky)"); vals.append(L["with"]["test_mean"]); errs.append(0); cols.append("#d9d9d9")
    for i, (v, e, c) in enumerate(zip(vals, errs, cols)):
        ax.bar(i, v, 0.62, color=c, edgecolor="white", linewidth=2, hatch="//" if i == 3 else ("xx" if i == 4 else None),
               yerr=e if e else None, capsize=4)
        ax.text(i, v + e + 0.015 * (yl[1] - yl[0]), f"{v:.2f}", ha="center", va="bottom", fontsize=10, color="#333333")
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, fontsize=9.5); ax.set_ylim(*yl)
    ax.set_ylabel("Macro-F1 (%)"); ax.grid(axis="y"); ax.set_axisbelow(True); ax.set_title(title, fontsize=12, loc="left")
fig.tight_layout(); fig.savefig(f"{F}/final_published.pdf"); plt.close(fig)
print("figures written to", F)
