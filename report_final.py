"""Final tables for the restructured manuscript.
Settings: primary split (10 seeds), confirmation split (fresh sample and split, 5 new seeds), large samples (3 seeds).
Usage: python report_final.py <manuscript folder>"""
import json, os, sys
from collections import Counter
import numpy as np
from scipy import stats
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"; T = f"{OUT}/tables"; os.makedirs(T, exist_ok=True)
E = "."
DS = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "edge": "Edge-IIoTset"}
V4 = f"{E}/v4"
SET = {"primary": dict(seeds=[42, 123, 456, 789, 1024, 2027, 3037, 4049, 5059, 6067], zseeds=[42, 123, 456, 789, 1024],
                       v31=f"{V4}/primary/v31", v32=f"{V4}/primary/v32", abl=f"{V4}/primary/v31", sota=f"{V4}/primary/sota"),
       "confirm": dict(seeds=[2027, 3037, 4049, 5059, 6067], zseeds=[2027, 3037, 4049, 5059, 6067], v31=f"{V4}/confirm/v31",
                       v32=f"{V4}/confirm/v32", abl=f"{V4}/confirm/v31", sota=f"{V4}/confirm/sota"),
       "large": dict(seeds=[42, 123, 456], zseeds=[], v31=f"{V4}/large/v31", v32=None, abl=None, sota=f"{V4}/large/sota")}
P = "LW-PGWGAN-IDS (Proposed Work)"
J = lambda p: json.load(open(p)) if os.path.exists(p) else None
fp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
summ = {}


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * ps[k]); adj[k] = min(1, run)
    return adj


ONLY = None   # restrict to a list of seeds (used for paired tests)


def closed(st, ds, k, m="f1"):
    S = SET[st]; v = []
    for s in (ONLY or S["seeds"]):
        if k in ("v3", "det", "detaug"):
            r = J(f"{S['v31']}/main_{ds}_{s}.json")
            if r: v.append(r[{"v3": "run", "det": "detector_only", "detaug": "detector_aug"}[k]][m])
        else:
            r = J(f"{S['sota']}/{ds}_{s}.json")
            if r: v.append(r["main"][k][m])
    return np.array(v)


def zero(st, ds, k, m):
    S = SET[st]; v = []
    for s in (ONLY or S["zseeds"]):
        if k == "v3": r = J(f"{S['v32']}/zero_{ds}_{s}.json"); x = r and r["runs"]["v3"]
        elif k.endswith("+tuned"): r = J(f"{S['abl']}/zeroabl_{ds}_{s}.json"); x = r and r["runs"][k]
        else: r = J(f"{S['sota']}/{ds}_{s}.json"); x = r and r["zero"][k]
        if x: v.append(x[m])
    return np.array(v)


def pm(v, nd=2, bold=False):
    if len(v) == 0: return "---"
    t = f"{v.mean():.{nd}f} $\\pm$ {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}"
    return f"\\textbf{{{t}}}" if bold else t


def table(name, cap, label, cols, head, rows, size="\\small"):
    with open(f"{T}/{name}.tex", "w") as f:
        f.write(f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{{cap}}}\n\\label{{{label}}}\n{size}\n\\resizebox{{\\linewidth}}{{!}}{{%\n"
                f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def _one(get, st, ds, k, s):
    globals()["ONLY"] = [s]; v = get(st, ds, k); globals()["ONLY"] = None; return v


def paired(a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; d = a - b
    p = stats.ttest_rel(a, b).pvalue if n > 1 and np.std(d) > 0 else (0.0 if np.all(d > 0) or np.all(d < 0) else 1.0)
    return d, float(p)


HEAD = "\\textbf{Method} & " + " & ".join(f"\\textbf{{{v}}}" for v in DS.values())
# ---------------------------------------------------------------- closed world tables
for st, lab in [("primary", "primary split, ten seeds"), ("confirm", "confirmation split (new sample and split, five new seeds)"),
                ("large", "large samples of up to 200,000 records, three seeds")]:
    ks = [("xgboost", "XGBoost~\\cite{chen2016xgboost}"), ("lightgbm", "LightGBM~\\cite{ke2017lightgbm}"), ("v3", f"\\textbf{{{P}}}")]
    rows = []
    for m, ml, sign in [("f1", "Macro-F1 (\\%)", 1), ("acc", "Accuracy (\\%)", 1), ("far", "False-alarm rate (\\%)", -1)]:
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{ml}}}}} \\\\")
        for k, nm in ks:
            cells = []
            for ds in DS:
                av = [q for q, _ in ks if len(closed(st, ds, q, m))]
                best = max(av, key=lambda q: sign * closed(st, ds, q, m).mean()) if av else None
                v = closed(st, ds, k, m); cells.append(pm(v, 2, k == best))
                summ[f"closed|{st}|{ds}|{k}|{m}"] = float(v.mean()) if len(v) else None
            rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
        if m != "far": rows.append("\\midrule")
    table(f"final_closed_{st}", f"Closed-world detection on the {lab} (mean $\\pm$ std over seeds; bold: best mean per dataset, lowest for the false-alarm rate).",
          f"tab:closed_{st}", "@{}lcccc@{}", HEAD, rows)

# ---------------------------------------------------------------- zero-day tables
ZK = [("xgboost", "XGBoost (confidence 0.6)"), ("lightgbm", "LightGBM (confidence 0.6)"),
      ("xgboost+tuned", "XGBoost + pseudo-zero-day rule"), ("lightgbm+tuned", "LightGBM + pseudo-zero-day rule"),
      ("boost+tuned", "Proposed, without generated unknowns"), ("v3", f"\\textbf{{{P}}}")]
for st, lab in [("primary", "primary split, five seeds"), ("confirm", "confirmation split, five seeds")]:
    rows = []
    for m, ml in [("f1_open", "Open-set macro-F1 (\\%)"), ("f1_unseen", "Unseen-attack F1 (\\%)"), ("f1_seen", "Known-class macro-F1 (\\%)")]:
        rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{ml}}}}} \\\\")
        for k, nm in ZK:
            cells = []
            for ds in DS:
                av = [q for q, _ in ZK if len(zero(st, ds, q, m))]
                best = max(av, key=lambda q: zero(st, ds, q, m).mean()) if av else None
                v = zero(st, ds, k, m); cells.append(pm(v, 1, k == best))
                summ[f"zero|{st}|{ds}|{k}|{m}"] = float(v.mean()) if len(v) else None
            rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
        if m != "f1_seen": rows.append("\\midrule")
    table(f"final_zero_{st}", f"Zero-day detection on the {lab}: two attack families per dataset are absent from training and must be rejected as unknown (mean $\\pm$ std). Rows 3--5 are ablations that give the baselines, and the proposed detector without generated unknown records, the pseudo-zero-day rule selection of Section~\\ref{{sec:openset}}.",
          f"tab:zero_{st}", "@{}lcccc@{}", HEAD, rows)

# ---------------------------------------------------------------- statistics (paired over seeds, Holm over datasets per family)
rows = []
fams = [("closed", "primary", "Closed world, macro-F1", lambda st, ds, k: closed(st, ds, k)),
        ("closed", "confirm", "Closed world, macro-F1", lambda st, ds, k: closed(st, ds, k)),
        ("closed", "large", "Closed world, macro-F1", lambda st, ds, k: closed(st, ds, k)),
        ("zero", "primary", "Zero day, open-set macro-F1", lambda st, ds, k: zero(st, ds, k, "f1_open")),
        ("zero", "confirm", "Zero day, open-set macro-F1", lambda st, ds, k: zero(st, ds, k, "f1_open"))]
SN = {"primary": "Primary", "confirm": "Confirmation", "large": "Large samples"}
for kind, st, nm, get in fams:
    info = []
    for ds in DS:
        b = max(["xgboost", "lightgbm"], key=lambda q: get(st, ds, q).mean() if len(get(st, ds, q)) else -1)
        common = [s for s in SET[st]["zseeds" if kind == "zero" else "seeds"] if all(len(x) for x in (_one(get, st, ds, "v3", s), _one(get, st, ds, b, s)))]
        if len(common) < 2: continue
        globals()["ONLY"] = common; v, w = get(st, ds, "v3"), get(st, ds, b); globals()["ONLY"] = None
        d, p = paired(v, w); info.append((ds, b, d, p))
    if not info: continue
    adj = holm([x[3] for x in info])
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{nm} --- {SN[st]} ({len(info[0][2])} seeds)}}}} \\\\")
    for (ds, b, d, p), pa in zip(info, adj):
        ver = ("Proposed better" if d.mean() > 0 else "Baseline better") if pa < 0.05 else "No significant difference"
        rows.append(f"{DS[ds]} & {'XGBoost' if b == 'xgboost' else 'LightGBM'} & ${d.mean():+.2f}$ & {int((d > 0).sum())}/{len(d)} & {fp(p)} & {fp(pa)} & {ver} \\\\")
        summ[f"stat|{kind}|{st}|{ds}"] = dict(best=b, diff=float(d.mean()), wins=int((d > 0).sum()), n=len(d), p=p, p_holm=float(pa))
table("final_stats", f"{P} against the stronger of XGBoost and LightGBM: mean paired difference (percentage points), seeds won, paired $t$-test $p$-value and Holm-adjusted $p$-value over the datasets of each block.",
      "tab:final_stats", "@{}llccccl@{}", "\\textbf{Dataset} & \\textbf{Stronger baseline} & \\textbf{$\\Delta$F1} & \\textbf{Wins} & \\textbf{$p$} & \\textbf{$p_{\\text{Holm}}$} & \\textbf{Verdict}", rows)

# ---------------------------------------------------------------- closed-world component ablation and decisions
rows = []
for st in ["primary", "confirm"]:
    rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{SN[st]} split}}}} \\\\")
    for k, nm in [("det", "Boosting ensemble (one seed, real data only)"), ("detaug", "+ seed bagging + validated augmentation"), ("v3", f"+ validated logit adjustment = \\textbf{{{P}}}")]:
        cells = []
        for ds in DS:
            v = closed(st, ds, k); cells.append(pm(v, 2)); summ[f"comp|{st}|{ds}|{k}"] = float(v.mean()) if len(v) else None
        rows.append(f"{nm} & " + " & ".join(cells) + " \\\\")
    if st == "primary": rows.append("\\midrule")
table("final_components", f"Closed-world macro-F1 (\\%) as the layers of {P} are added (mean $\\pm$ std).", "tab:components",
      "@{}lcccc@{}", "\\textbf{Configuration} & " + " & ".join(f"\\textbf{{{v}}}" for v in DS.values()), rows)

rows = []
for st in ["primary", "confirm", "large"]:
    for ds in DS:
        R = [J(f"{SET[st]['v31']}/main_{ds}_{s}.json") for s in SET[st]["seeds"]]; R = [r for r in R if r]
        if not R: continue
        c = Counter(x for r in R for x in r["selected"]); aug = sum(1 for r in R if r["selected"]); la = sum(1 for r in R if r["la_used"])
        taus = [r["tau"] for r in R if r["la_used"]]
        rule = ""
        if st != "large":
            Z = [J(f"{SET[st]['v32']}/zero_{ds}_{s}.json") for s in SET[st]["zseeds"]]; Z = [z for z in Z if z]
            rc = Counter(z["rule"].replace("unk=0,", "").replace("unk=1,", "unk,").replace("conf=0.0", "no conf.").replace("conf=", "$c$=").replace("dist=None", "no dist.").replace("dist=", "$q$=").replace(",", ", ") for z in Z)
            rule = "; ".join(f"{k} ({v})" for k, v in rc.most_common(2))
        cls = ", ".join(f"{k.replace('_', chr(92) + '_').replace('&', chr(92) + '&')} ({v})" for k, v in c.most_common(3)) or "none"
        rows.append(f"{SN[st]} & {DS[ds]} & {aug}/{len(R)} & {cls} & {la}/{len(R)} & " + (f"{np.mean(taus):.2f}" if taus else "---") + f" & {rule or '---'} \\\\")
        summ[f"policy|{st}|{ds}"] = dict(aug=aug, n=len(R), la=la, classes=dict(c))
table("final_policy", f"Decisions of the validated layers of {P}: runs in which synthetic records were accepted (and for which classes), runs in which logit adjustment passed both tests (with the mean $\\tau$), and the most frequently selected open-set rules (number of seeds).",
      "tab:policy", "@{}llclccl@{}", "\\textbf{Setting} & \\textbf{Dataset} & \\textbf{Aug.} & \\textbf{Augmented classes} & \\textbf{LA} & \\textbf{Mean $\\tau$} & \\textbf{Selected rejection rules}", rows, size="\\scriptsize")

# ---------------------------------------------------------------- efficiency
eff = J(f"{E}/efficiency_prop.json")
if eff:
    rows = []
    for ds in DS:
        r = eff[ds]
        rows.append(f"{DS[ds]} & {P} & {r['latency_ms'] + r['knn_latency_ms']:.1f} & {r['throughput']:,.0f} & {r['size_mb'] + r['knn_size_mb']:.1f} & {r['train_s']:.0f} \\\\")
        for k, nm in [("xgboost", "XGBoost"), ("lightgbm", "LightGBM")]:
            rows.append(f" & {nm} & {r[k]['latency_ms']:.1f} & {r[k]['throughput']:,.0f} & {r[k]['size_mb']:.1f} & {r[k]['train_s']:.0f} \\\\")
        if ds != "edge": rows.append("\\midrule")
    table("final_efficiency", f"Inference and training cost on two CPU cores (primary split, seed 42). For {P}, latency, throughput and size include the nearest-neighbour index of the rejection rule; training time is that of the seed-bagged detector alone.",
          "tab:efficiency_final", "@{}llrrrr@{}", "\\textbf{Dataset} & \\textbf{Detector} & \\textbf{Latency (ms/flow)} & \\textbf{Throughput (flows/s)} & \\textbf{Size (MB)} & \\textbf{Training (s)}", rows)

json.dump(summ, open(f"{E}/summary_final.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k.startswith("stat")}, indent=0)[:3000])
