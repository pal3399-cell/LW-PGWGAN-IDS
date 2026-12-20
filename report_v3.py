"""Tables for LW-PGWGAN-IDS v3: closed world (results_v31), zero day (results_v32), ablation, statistics, published results."""
import glob, json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report
from report import pm, table, DS
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"
report.T = f"{OUT}/tables"
E = "."; SEEDS = [42, 123, 456, 789, 1024]
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
summ = {}


fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * ps[k]); adj[k] = min(1, run)
    return adj


def closed(ds, k, m="f1"):
    if k == "v3": return np.array([J(f"{E}/results_v31/main_{ds}_{s}.json")["run"][m] for s in SEEDS])
    if k == "v3det": return np.array([J(f"{E}/results_v31/main_{ds}_{s}.json")["detector_only"][m] for s in SEEDS])
    if k == "v2": return np.array([J(f"{E}/results_v2/main_{ds}_{s}.json")["run"][m] for s in SEEDS])
    if k == "lw": return np.array([r["runs"]["lw@1.0"][m] if "runs" in r else np.nan for r in [J(f"{E}/results5/main_{ds}_{s}.json") for s in SEEDS]])
    return np.array([J(f"{E}/results_sota/{ds}_{s}.json")["main"][k][m] for s in SEEDS])


def zero(ds, k, m):
    if k == "v3": return np.array([J(f"{E}/results_v32/zero_{ds}_{s}.json")["runs"]["v3"][m] for s in SEEDS if J(f"{E}/results_v32/zero_{ds}_{s}.json")])
    if k in ("v2", "base+dist"): return np.array([J(f"{E}/results_v2/zero_{ds}_{s}.json")["runs"][k][m] for s in SEEDS])
    if k.endswith("+tuned"):
        r = [J(f"{E}/results_v31/zeroabl_{ds}_{s}.json") for s in SEEDS]; return np.array([x["runs"][k][m] for x in r if x])
    return np.array([J(f"{E}/results_sota/{ds}_{s}.json")["zero"][k][m] for s in SEEDS])


# ---------------- closed world
ks = [("xgboost", "XGBoost~\\cite{chen2016xgboost}"), ("lightgbm", "LightGBM~\\cite{ke2017lightgbm}"),
      ("v2", "LW-PGWGAN-IDS v2"), ("v3det", "v3 detector only (no aug., no LA)"), ("v3", "\\textbf{LW-PGWGAN-IDS v3}")]
rows = []
for m, lab, nd, sign in [("f1", "Macro-F1 (\\%)", 2, 1), ("acc", "Accuracy (\\%)", 2, 1), ("far", "FAR (\\%)", 2, -1)]:
    rows.append(f"\\multicolumn{{{len(DS)+1}}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
    for k, nm in ks:
        cells = []
        for ds in DS:
            best = max([q for q, _ in ks], key=lambda q: sign * np.nanmean(closed(ds, q, m)))
            v = closed(ds, k, m); cells.append(pm(v, nd, bold=(k == best))); summ[f"closed|{ds}|{k}|{m}"] = float(np.nanmean(v))
        rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    if m != "far": rows.append("\\midrule")
table("v3_closed", "Closed-world comparison of LW-PGWGAN-IDS v3 with the gradient-boosting detectors and v2 (mean $\\pm$ std over five seeds, identical splits). Bold marks the best mean per dataset (lowest for FAR).",
      "tab:v3_closed", "@{}l" + "c" * len(DS) + "@{}", "\\textbf{Method} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS), rows, size="\\small", resize=True)

# ---------------- closed-world statistics (paired over seeds; Holm over datasets)
rows = []; ps = []; info = []
for ds in DS:
    v = closed(ds, "v3"); b = max(["xgboost", "lightgbm"], key=lambda q: closed(ds, q).mean()); w = closed(ds, b)
    d = v - w; t, p = stats.ttest_rel(v, w); ps.append(p); info.append((ds, b, d, int((d > 0).sum())))
adj = holm(np.array(ps))
for (ds, b, d, wins), p, pa in zip(info, ps, adj):
    verdict = ("v3 better" if d.mean() > 0 else "baseline better") if pa < 0.05 else "no significant difference"
    rows.append(f"{DS[ds]} & {'XGBoost' if b == 'xgboost' else 'LightGBM'} & ${d.mean():+.2f}$ & {wins}/5 & {fp(p)} & {fp(pa)} & {verdict} \\\\")
    summ[f"stat|{ds}"] = dict(best=b, diff=float(d.mean()), wins=wins, p=float(p), p_holm=float(pa))
table("v3_stats", "Macro-F1 of LW-PGWGAN-IDS v3 against the stronger gradient-boosting detector on each dataset: mean paired difference over the five seeds (percentage points), seeds won, paired $t$-test $p$-value and Holm-adjusted $p$-value over the four datasets.",
      "tab:v3_stats", "@{}llccccl@{}", "\\textbf{Dataset} & \\textbf{Strongest baseline} & \\textbf{$\\Delta$F1} & \\textbf{Wins} & \\textbf{$p$} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Verdict}", rows, size="\\small", resize=True)

# ---------------- policy
rows = []
for ds in DS:
    R = [J(f"{E}/results_v31/main_{ds}_{s}.json") for s in SEEDS]
    aug = sum(1 for r in R if r["selected"]); la = sum(1 for r in R if r["la_used"])
    from collections import Counter
    c = Counter(x for r in R for x in r["selected"])
    taus = [r["tau"] for r in R if r["la_used"]]
    rows.append(f"{DS[ds]} & {aug}/5 & " + (", ".join(f"{k.replace('_', '\\_').replace('&', '\\&')} ({v})" for k, v in c.most_common()) or "none") +
                f" & {la}/5 & " + (f"{np.mean(taus):.2f}" if taus else "---") + " \\\\")
table("v3_policy", "Validated decisions of LW-PGWGAN-IDS v3 over the five seeds: runs in which synthetic records were accepted (and for which classes), and runs in which logit adjustment passed both the out-of-fold and the validation test (with the mean selected $\\tau$).",
      "tab:v3_policy", "@{}lclcc@{}", "\\textbf{Dataset} & \\textbf{Aug.} & \\textbf{Augmented classes (seeds)} & \\textbf{LA} & \\textbf{Mean $\\tau$}", rows, size="\\small", resize=False)

# ---------------- zero day
zk = [("xgboost", "XGBoost (conf. 0.6)"), ("lightgbm", "LightGBM (conf. 0.6)"), ("base+dist", "Ensemble + distance rule"), ("v2", "LW-PGWGAN-IDS v2"),
      ("xgboost+tuned", "XGBoost + selected rule (ablation)"), ("lightgbm+tuned", "LightGBM + selected rule (ablation)"),
      ("boost+tuned", "v3 detector, no generated unknowns (ablation)"), ("v3", "\\textbf{LW-PGWGAN-IDS v3}")]
rows = []
for m, lab in [("f1_open", "Open-set macro-F1 (\\%)"), ("f1_unseen", "Unseen-attack F1 (\\%)"), ("f1_seen", "Known-class macro-F1 (\\%)")]:
    rows.append(f"\\multicolumn{{{len(DS)+1}}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
    avail = {ds: [k for k, _ in zk if len(zero(ds, k, m))] for ds in DS}
    for k, nm in zk:
        cells = []
        for ds in DS:
            v = zero(ds, k, m); best = max(avail[ds], key=lambda q: zero(ds, q, m).mean())
            cells.append(pm(v, 1, bold=(k == best)) if len(v) else "---"); summ[f"zero|{ds}|{k}|{m}"] = float(v.mean()) if len(v) else None
        rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    if m != "f1_seen": rows.append("\\midrule")
table("v3_zero", "Zero-day evaluation: two attack classes per dataset are absent from training and must be rejected as unknown at test time (mean $\\pm$ std over five seeds). The rejection rule of v3 is selected on pseudo-zero-days built from known classes only; the ablation rows apply the same selection to detectors trained without generated unknown records.",
      "tab:v3_zero", "@{}l" + "c" * len(DS) + "@{}", "\\textbf{Method} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS), rows, size="\\small", resize=True)

# zero-day stats: v3 vs best of xgb/lgbm on open-set F1
rows = []; ps = []; info = []
for ds in DS:
    v = zero(ds, "v3", "f1_open"); b = max(["xgboost", "lightgbm"], key=lambda q: zero(ds, q, "f1_open").mean()); w = zero(ds, b, "f1_open")[:len(v)]
    d = v - w; p = stats.ttest_rel(v, w).pvalue if np.std(d) > 0 else 0.0; ps.append(p); info.append((ds, b, d))
adj = holm(np.array(ps))
for (ds, b, d), p, pa in zip(info, ps, adj):
    verdict = ("v3 better" if d.mean() > 0 else "baseline better") if pa < 0.05 else "no significant difference"
    rows.append(f"{DS[ds]} & {'XGBoost' if b == 'xgboost' else 'LightGBM'} & ${d.mean():+.1f}$ & {int((d > 0).sum())}/{len(d)} & {fp(p)} & {fp(pa)} & {verdict} \\\\")
    summ[f"zstat|{ds}"] = dict(best=b, diff=float(d.mean()), p=float(p), p_holm=float(pa))
table("v3_zero_stats", "Open-set macro-F1 of LW-PGWGAN-IDS v3 against the stronger gradient-boosting detector in the zero-day setting (paired over seeds, Holm-adjusted over the four datasets).",
      "tab:v3_zero_stats", "@{}llccccl@{}", "\\textbf{Dataset} & \\textbf{Strongest baseline} & \\textbf{$\\Delta$F1} & \\textbf{Wins} & \\textbf{$p$} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Verdict}", rows, size="\\small", resize=True)

json.dump(summ, open(f"{E}/summary_v3.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if "stat" in k}, indent=1))
