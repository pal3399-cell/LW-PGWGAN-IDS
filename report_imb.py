"""Tables and figure for the imbalance-method comparison on the final pipeline (primary split, 5 seeds).
Writes tables/imbalance_final.tex, tables/train_time_final.tex and figures/final_imbalance.pdf into the paper folder,
and imb_summary.json."""
import json, os, sys, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
E = "."; P = sys.argv[1] if len(sys.argv) > 1 else "./build"
S = [42, 123, 456, 789, 1024]; DS = ["iot23", "unsw", "ton", "edge"]
N = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "edge": "Edge-IIoTset"}
M = [("none", "XGBoost (no oversampling)"), ("ros", "+ Random oversampling"), ("cw", "+ Class weighting"),
     ("smote", "+ SMOTE~\\cite{chawla2002smote}"), ("adasyn", "+ ADASYN~\\cite{he2008adasyn}"),
     ("cvae", "+ Conditional VAE~\\cite{kingma2013auto}"), ("cgan", "+ CGAN~\\cite{mirza2014conditional}"),
     ("wgangp", "+ WGAN-GP (static)"), ("lw", "+ Progressive WGAN-GP, fixed ratio (initial design)")]
J = lambda f: json.load(open(f))
out, f1 = {}, {}
for ds in DS:
    fs = [f"{E}/v4/primary/imb/{ds}_{s}.json" for s in S]
    if not all(os.path.exists(f) for f in fs): continue
    R = [J(f) for f in fs]
    f1[ds] = {k: np.array([r["runs"][k].get("f1", np.nan) for r in R]) for k, _ in M}
    f1[ds]["prop"] = np.array([J(f"{E}/v4/primary/v31/main_{ds}_{s}.json")["run"]["f1"] for s in S])
    f1[ds]["far"] = {k: np.mean([r["runs"][k].get("far", np.nan) for r in R]) for k, _ in M}
    f1[ds]["far"]["prop"] = np.mean([J(f"{E}/v4/primary/v31/main_{ds}_{s}.json")["run"]["far"] for s in S])
    f1[ds]["gen"] = {k: np.array([r["gen_s"][k] for r in R]) / 60 for k in ["cgan", "cvae", "wgangp", "lw"]}
    # paired tests: proposed vs each method, Holm over the 9 comparisons of the dataset
    ps, ds_out = [], {}
    for k, _ in M:
        d = f1[ds]["prop"] - f1[ds][k]
        if np.isnan(d).any():
            ds_out[k] = dict(mean=float("nan"), std=float("nan"), diff=float("nan"), wins=0, p=float("nan")); ps.append(np.nan); continue
        p = stats.ttest_rel(f1[ds]["prop"], f1[ds][k]).pvalue
        ds_out[k] = dict(mean=float(f1[ds][k].mean()), std=float(f1[ds][k].std(ddof=1)), diff=float(d.mean()),
                         wins=int((d > 0).sum()), p=float(p)); ps.append(p)
    ps = np.array(ps); ok = ~np.isnan(ps); idx = np.where(ok)[0]; m = len(idx); adj = np.full(len(ps), np.nan); run = 0
    for i, j in enumerate(idx[np.argsort(ps[idx])]): run = max(run, min(1, (m - i) * ps[j])); adj[j] = run
    for (k, _), a in zip(M, adj): ds_out[k]["p_holm"] = float(a)
    ds_out["prop"] = dict(mean=float(f1[ds]["prop"].mean()), std=float(f1[ds]["prop"].std(ddof=1)))
    ds_out["best"] = max((k for k, _ in M), key=lambda k: np.nan_to_num(f1[ds][k].mean(), nan=-1))
    out[ds] = ds_out
json.dump(out, open(f"{E}/imb_summary.json", "w"), indent=1)
done = [d for d in DS if d in out]
print("datasets complete:", done)
for ds in done:
    print(N[ds], "prop %.2f" % out[ds]["prop"]["mean"], " ".join(f"{k}={out[ds][k]['mean']:.2f}({out[ds][k]['diff']:+.2f},p={out[ds][k]['p_holm']:.3f})" for k, _ in M))
if len(done) < 4: sys.exit(0)

# ---- table
def cell(ds, k):
    v = out[ds][k]
    if np.isnan(v["mean"]): return "n/a$^{a}$"
    s = f"{v['mean']:.2f} $\\pm$ {v['std']:.2f}"
    best = np.nanmax([out[ds][kk]["mean"] for kk, _ in M] + [out[ds]["prop"]["mean"]])
    if abs(v["mean"] - best) < 1e-9: s = f"\\textbf{{{s}}}"
    if k != "prop":
        mark = "$^{\\uparrow}$" if v["p_holm"] < 0.05 and v["diff"] > 0 else ("$^{\\downarrow}$" if v["p_holm"] < 0.05 else "")
        s += mark
    return s
rows = [f"{lab} & " + " & ".join(cell(ds, k) for ds in DS) + " \\\\" for k, lab in M]
rows.append("\\midrule\n\\textbf{LW-PGWGAN-IDS (Proposed Work)} & " + " & ".join(cell(ds, "prop") for ds in DS) + " \\\\")
t = r"""\begin{table}[htbp]
\centering
\caption{Imbalance-handling methods on the final pipeline (primary split, macro-F1 \%, mean $\pm$ std over the five seeds 42, 123, 456, 789 and 1024). Each method oversamples every attack class smaller than the majority class to twice its size (capped at the majority size) or reweights the classes, and feeds the XGBoost detector of the baseline with the same hyperparameters. LW-PGWGAN-IDS (Proposed Work) on the same seeds. $^{\uparrow}$/$^{\downarrow}$: LW-PGWGAN-IDS significantly better/worse than the method (paired $t$-test, Holm-adjusted over the nine methods of a dataset, $p < 0.05$). Bold: best mean per dataset.}
\label{tab:imbalance_final}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Method} & \textbf{IoT-23} & \textbf{UNSW-NB15} & \textbf{ToN-IoT} & \textbf{Edge-IIoTset} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\par\smallskip{\footnotesize $^{a}$ADASYN is undefined on Edge-IIoTset: for at least one minority class no nearest neighbour belongs to another class, so its density weights divide by zero.}
\end{table}
"""
open(f"{P}/tables/imbalance_final.tex", "w").write(t)

# ---- generator training time
G = [("lw", "Progressive WGAN-GP (initial design)"), ("wgangp", "WGAN-GP (static)"), ("cgan", "CGAN~\\cite{mirza2014conditional}"),
     ("cvae", "Conditional VAE~\\cite{kingma2013auto}")]
gp = {}
for ds in DS:
    gp[ds] = np.array([J(f"{E}/v4/primary/v31/main_{ds}_{s}.json")["minutes"] for s in S])
rows = [f"{lab} & " + " & ".join(f"{f1[ds]['gen'][k].mean():.1f} $\\pm$ {f1[ds]['gen'][k].std(ddof=1):.1f}" for ds in DS) + " \\\\" for k, lab in G]
rows.append("\\midrule\nLW-PGWGAN-IDS (Proposed Work), full closed-world training & " +
            " & ".join(f"{gp[ds].mean():.1f} $\\pm$ {gp[ds].std(ddof=1):.1f}" for ds in DS) + " \\\\")
t = r"""\begin{table}[htbp]
\centering
\caption{Training time on two CPU cores (minutes, mean $\pm$ std over five seeds, primary split). Generators: 100 epochs of 10 iterations, including sampling. LW-PGWGAN-IDS: the complete closed-world training run, i.e.\ the typed generator, the augmentation test, the seed-bagged detector and the out-of-fold logit adjustment.}
\label{tab:train_time_final}
\small
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Component} & \textbf{IoT-23} & \textbf{UNSW-NB15} & \textbf{ToN-IoT} & \textbf{Edge-IIoTset} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(f"{P}/tables/train_time_final.tex", "w").write(t)

# ---- figure: per dataset, difference to plain XGBoost (mean +- std of paired differences)
C = {"prop": "#7b4fd6", "other": "#9aa4b2", "gan": "#3b82c4"}
fig, axs = plt.subplots(2, 2, figsize=(13, 10), sharey=False); axs = axs.ravel()
keys = [k for k, _ in M[1:]] + ["prop"]
labs = ["ROS", "Class wt.", "SMOTE", "ADASYN", "CVAE", "CGAN", "WGAN-GP", "Prog. WGAN-GP\n(fixed ratio)", "LW-PGWGAN-IDS\n(Proposed Work)"]
for ax, ds in zip(axs, DS):
    d = [f1[ds][k] - f1[ds]["none"] for k in keys]; mu = [np.nan_to_num(x.mean()) for x in d]; sd = [np.nan_to_num(x.std(ddof=1)) for x in d]
    cols = [C["prop"] if k == "prop" else (C["gan"] if k in ("cvae", "cgan", "wgangp", "lw") else C["other"]) for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, mu, xerr=sd, color=cols, edgecolor="white", linewidth=2, capsize=3, hatch=None)
    ax.barh(y[-1], mu[-1], color=C["prop"], edgecolor="white", linewidth=2, hatch="//")
    ax.axvline(0, color="#333333", lw=1)
    for yy, x in zip(y, d):
        if np.isnan(x).any(): ax.text(0, yy, "  n/a (undefined)", va="center", ha="left" if ds != "edge" else "right", fontsize=9, color="#555555")
    ax.set_yticks(y); ax.set_yticklabels(labs if ds in ("iot23", "ton") else [], fontsize=10.5)
    ax.set_title(N[ds], fontsize=13, loc="left"); ax.grid(axis="x", alpha=0.4); ax.set_axisbelow(True)
    ax.set_xlabel("Macro-F1 change vs. XGBoost (pp)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C["other"], label="Resampling / class weighting"), Patch(color=C["gan"], label="Generative augmentation"),
                    Patch(facecolor=C["prop"], hatch="//", edgecolor="white", label="LW-PGWGAN-IDS (Proposed Work)")],
           loc="lower center", ncol=3, frameon=False, fontsize=10.5)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{P}/figures/final_imbalance.pdf"); plt.close(fig)
print("written")
