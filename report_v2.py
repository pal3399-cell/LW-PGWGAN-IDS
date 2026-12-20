"""Tables for the v2 manuscript: diagnosis, closed-world comparison, zero-day comparison, statistics."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import pm, welch, table, DS, NAMES, vals
import report
R5, RV = "./results5", "./results_v2"
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"
report.T = f"{OUT}/tables"; T = report.T
def L(p): return [json.load(open(f)) for f in sorted(glob.glob(p))]
M5 = {ds: L(f"{R5}/main_{ds}_*.json") for ds in DS}
MV = {ds: L(f"{RV}/main_{ds}_*.json") for ds in DS}
Z5 = {ds: L(f"{R5}/zero_{ds}_*.json") for ds in DS}
ZV = {ds: L(f"{RV}/zero_{ds}_*.json") for ds in DS}
SO = {ds: L(f"./results_sota/{ds}_*.json") for ds in DS}
def v2v(ds, m): return np.array([r["run"][m] for r in MV[ds]], float)
summ = {}

# ---- diagnosis
D = json.load(open(f"{RV}/diagnosis_seed42_val.json")); rows = []
for ds in DS:
    x = D[ds]; c = x["top_confusions"][0]
    rows.append(f"{DS[ds]} & {', '.join(x['minority']).replace('_', '\\_')} & " + " & ".join(f"{v:.1f}" for v in x["minority_f1"]) +
                f" & {c[1].replace('_', '\\_')} $\\rightarrow$ {c[2].replace('_', '\\_')} ({c[0]}) \\\\")
table("diagnosis", "Diagnosis of the original design (validation split, seed 42, no augmentation). Minority-class F1 when the training records of the minority classes (below 10\\% of the majority class) are reduced to 100\\%, 50\\% and 25\\%, and the most frequent confusion (count of validation records).",
      "tab:diagnosis", "@{}llccc l@{}",
      "\\textbf{Dataset} & \\textbf{Minority classes} & \\textbf{100\\%} & \\textbf{50\\%} & \\textbf{25\\%} & \\textbf{Most frequent confusion}", rows, size="\\small", resize=True)

# ---- closed world
ks = ["xgboost", "lightgbm", "noaug", "ros", "cw", "smote", "adasyn", "cvae", "cgan", "wgangp", "lw@1.0", "v2"]
nm = dict(NAMES); nm["lw@1.0"] = "LW-PGWGAN-IDS (original design)"; nm["v2"] = "\\textbf{LW-PGWGAN-IDS v2}"; nm["xgboost"] = "XGBoost~\\cite{chen2016xgboost} (no aug.)"; nm["lightgbm"] = "LightGBM~\\cite{ke2017lightgbm} (no aug.)"; nm["noaug"] = "Ensemble, no augmentation"
def get(ds, k, m):
    if k == "v2": return v2v(ds, m)
    if k in ("xgboost", "lightgbm"): return np.array([r["main"][k][m] for r in SO[ds]], float)
    return vals(M5[ds], k, m)
rows = []
for m, lab, nd in [("f1", "Macro-F1 (\\%)", 2), ("eta", "$\\eta_{\\text{rare}}$", 3), ("far", "FAR (\\%)", 2)]:
    rows.append(f"\\multicolumn{{{len(DS)+2}}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
    sign = -1 if m == "far" else 1
    means = {ds: {k: (np.mean(get(ds, k, m)) if len(get(ds, k, m)) else np.nan) for k in ks} for ds in DS}
    ok = {ds: [k for k in ks if np.isfinite(means[ds][k])] for ds in DS}
    ranks = {ds: {k: r for r, k in enumerate(sorted(ok[ds], key=lambda k: -sign * means[ds][k]), 1)} for ds in DS}
    for k in ks:
        cells = [pm(get(ds, k, m), nd, bold=(max(ok[ds], key=lambda q: sign * means[ds][q]) == k)) if k in ok[ds] else "n/a" for ds in DS]
        mr = np.mean([ranks[ds][k] for ds in DS if k in ranks[ds]]); summ[f"rank|{m}|{k}"] = float(mr)
        rows.append(f"{nm[k]} & " + " & ".join(cells) + f" & {mr:.1f} \\\\")
        for ds in DS: summ[f"{ds}|{k}|{m}"] = float(means[ds][k])
    if m != "far": rows.append("\\midrule")
table("v2_closed", "Closed-world comparison on the four datasets (mean $\\pm$ std over five seeds; same splits, seeds and IDS ensemble for every strategy). Bold marks the best mean per dataset (lowest for FAR); the last column is the mean rank across the datasets on which the method ran. ADASYN is undefined on Edge-IIoTset (n/a).",
      "tab:v2_closed", "@{}l" + "c" * len(DS) + "c@{}",
      "\\textbf{Method} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS) + " & \\textbf{Mean rank}", rows, size="\\small", resize=True)

# augmentation decisions
rows = []
for ds in DS:
    sel = [r["selected"] for r in MV[ds]]
    from collections import Counter
    c = Counter(x for s in sel for x in s)
    rows.append(f"{DS[ds]} & {sum(1 for s in sel if s)}/5 & " + (", ".join(f"{k.replace('_', '\\_').replace('&', '\\&')} ({v})" for k, v in c.most_common()) or "none") + " \\\\")
table("v2_policy", "Validated augmentation decisions of LW-PGWGAN-IDS v2: number of seeds in which synthetic records were accepted for at least one class, and how often each class was augmented (out of five seeds).",
      "tab:v2_policy", "@{}lcl@{}", "\\textbf{Dataset} & \\textbf{Seeds with augmentation} & \\textbf{Augmented classes (count)}", rows, size="\\small")

# ---- zero day
rows = []
for ds in DS:
    def zv(k, m): return np.array([r["runs"][k][m] for r in ZV[ds]], float)
    def z5(m): return np.array([r["runs"]["lw"][m] for r in Z5[ds]], float)
    for m, lab in [("f1_unseen", "Unseen F1"), ("f1_open", "Open-set F1"), ("f1_seen", "Seen F1")]:
        cand = {"xgb": np.array([r["zero"]["xgboost"][m] for r in SO[ds]], float), "lgbm": np.array([r["zero"]["lightgbm"][m] for r in SO[ds]], float),
                "base": zv("base", m), "dist": zv("base+dist", m), "v1": z5(m), "v2": zv("v2", m)}
        best = max(cand, key=lambda k: cand[k].mean())
        rows.append(f"{DS[ds] if m == 'f1_unseen' else ''} & {lab} & " + " & ".join(pm(cand[k], 1, bold=(k == best)) for k in ["xgb", "lgbm", "base", "dist", "v1", "v2"]) + " \\\\")
        for k in cand: summ[f"zero|{ds}|{k}|{m}"] = float(cand[k].mean())
    if ds != list(DS)[-1]: rows.append("\\midrule")
table("v2_zero", "Zero-day open-world comparison (two attack families withheld; mean $\\pm$ std over five seeds, \\%). \\emph{XGBoost}, \\emph{LightGBM} and \\emph{Baseline} (the IDS ensemble): maximum-probability rejection at 0.6, no augmentation; \\emph{+ distance}: additionally rejects records whose fifth-nearest training record is farther than the 95th percentile of known validation records; \\emph{Original}: LW-PGWGAN-IDS original design (augmentation of known classes); \\emph{v2}: generated unknown class. Bold marks the best mean per row.",
      "tab:v2_zero", "@{}llcccccc@{}",
      "\\textbf{Dataset} & \\textbf{Metric} & \\textbf{XGBoost} & \\textbf{LightGBM} & \\textbf{Baseline} & \\textbf{+ distance} & \\textbf{Original} & \\textbf{v2}", rows, size="\\small", resize=True)

# ---- statistics
tests = []
for ds in DS:
    f = v2v(ds, "f1")
    tests.append((DS[ds], "Macro-F1", "v2 vs.\\ no augmentation", f, vals(M5[ds], "noaug", "f1")))
    tests.append((DS[ds], "Macro-F1", "v2 vs.\\ original design", f, vals(M5[ds], "lw@1.0", "f1")))
    bestb = max([k for k in ks if k not in ("v2", "lw@1.0", "noaug", "xgboost", "lightgbm") and len(vals(M5[ds], k, "f1"))], key=lambda k: vals(M5[ds], k, "f1").mean())
    tests.append((DS[ds], "Macro-F1", f"v2 vs.\\ {NAMES[bestb].split('~')[0]} (best baseline)", f, vals(M5[ds], bestb, "f1")))
    sb = max(["xgboost", "lightgbm"], key=lambda k: get(ds, k, "f1").mean())
    tests.append((DS[ds], "Macro-F1", f"v2 vs.\\ {'XGBoost' if sb == 'xgboost' else 'LightGBM'}", f, get(ds, sb, "f1")))
    zz = lambda k: np.array([r["runs"][k]["f1_unseen"] for r in ZV[ds]], float)
    tests.append((DS[ds], "Unseen F1", "v2 vs.\\ baseline", zz("v2"), zz("base")))
    tests.append((DS[ds], "Unseen F1", "v2 vs.\\ + distance", zz("v2"), zz("base+dist")))
res = [welch(a, b) for *_, a, b in tests]
ps = np.array([r[5] for r in res]); ps = np.nan_to_num(ps, nan=1.0); o = np.argsort(ps); adj = np.empty_like(ps); prev = 0
for i, j in enumerate(o): prev = max(prev, min(1, (len(ps) - i) * ps[j])); adj[j] = prev
rows = []
for (dsn, met, comp, a, b), (dlt, lo, hi, t, df, p), pa in zip(tests, res, adj):
    pt = "$<10^{-4}$" if pa < 1e-4 else f"{pa:.4f}" if pa < 0.01 else f"{pa:.3f}"
    rows.append(f"{dsn} & {met} & {comp} & ${dlt:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & {pt} \\\\")
    summ[f"stat|{dsn}|{met}|{comp}"] = [float(dlt), float(lo), float(hi), float(pa)]
table("v2_stats", f"Statistical validation of LW-PGWGAN-IDS v2 (Welch's $t$-test, {len(tests)} comparisons, Holm-adjusted $p$; $\\Delta$ in percentage points).",
      "tab:v2_stats", "@{}lllccc@{}", "\\textbf{Dataset} & \\textbf{Metric} & \\textbf{Comparison} & $\\boldsymbol{\\Delta}$ & \\textbf{95\\% CI} & $\\boldsymbol{p_{\\text{Holm}}}$",
      rows, size="\\scriptsize", resize=True)
json.dump(summ, open(f"{RV}/summary_v2.json", "w"), indent=1)
print("v2 report written")
