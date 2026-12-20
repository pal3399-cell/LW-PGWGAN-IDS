"""Aggregate experiment results into LaTeX tables and figures for the manuscript.

All values produced here come from runs of run.py on public data. Every table body is wrapped
in \\color{repro} (the revision colour of the marked manuscript; black in the clean copy).
"""
import glob, json, math, os, sys
import numpy as np
from scipy import stats

R = os.environ.get("RESDIR", "./results"); C = "./cache"
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"
T, F = f"{OUT}/tables", f"{OUT}/figures"
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
DS = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "ton": "ToN-IoT", "edge": "Edge-IIoTset"}
LAST = list(DS)[-1]
NAMES = {"noaug": "No augmentation", "ros": "Random oversampling", "cw": "Class weighting",
         "smote": "SMOTE~\\cite{chawla2002smote}", "adasyn": "ADASYN~\\cite{he2008adasyn}",
         "cvae": "Conditional VAE~\\cite{kingma2013auto}", "vanilla": "Vanilla GAN",
         "cgan": "CGAN~\\cite{mirza2014conditional}", "wgangp": "WGAN-GP (static, no FM)",
         "lw@1.0": "LW-PGWGAN-IDS", "lw": "LW-PGWGAN-IDS", "noprog": "w/o progressive training",
         "nogp": "w/o gradient penalty (weight clipping)", "nofm": "w/o feature matching",
         "nocond": "w/o conditional generation"}


def load(prefix):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{prefix}_*.json"))]


def vals(runs, key, m):
    return np.array([r["runs"][key][m] for r in runs if key in r["runs"] and m in r["runs"][key]], float)


def pm(v, nd=2, bold=False):
    if len(v) == 0 or np.all(np.isnan(v)): return "---"
    s = f"{np.nanmean(v):.{nd}f} \\pm {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.{nd}f}"
    return f"$\\mathbf{{{s}}}$" if bold else f"${s}$"


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else np.nan
    d = a.mean() - b.mean(); h = stats.t.ppf(0.975, df) * math.sqrt(va + vb) if va + vb > 0 else 0
    return d, d - h, d + h, t, df, p


def table(name, caption, label, colspec, header, rows, note=None, size="\\small", resize=False):
    body = "\n".join(rows)
    tab = f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"
    if resize: tab = "\\resizebox{\\linewidth}{!}{%\n" + tab + "}"
    s = (f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{\\repro{{{caption}}}}}\n\\label{{{label}}}\n{size}\n"
         f"\\color{{repro}}\n{tab}\n" + (f"\n\\par\\smallskip{{\\footnotesize {note}}}\n" if note else "") + "\\end{table}\n")
    open(f"{T}/{name}.tex", "w").write(s)


def main():
    M = {ds: load(f"main_{ds}") for ds in DS}
    Z = {ds: load(f"zero_{ds}") for ds in DS}
    X = load("cross")
    nseeds = {ds: len(v) for ds, v in M.items()}
    print("seeds:", nseeds, {ds: len(v) for ds, v in Z.items()}, "cross", len(X))
    io = M["iot23"]
    summ = {}

    # ---- dataset summary
    rows = []; rows2 = []
    SRC = {"iot23": "717,649", "unsw": "257,673", "ton": "93,676", "edge": "156,986"}
    UNIT = {"iot23": "flows", "unsw": "flows", "ton": "flows", "edge": "packets"}
    ZH = {"iot23": "Attack, Okiru", "unsw": "Worms, Shellcode", "ton": "mitm, ransomware", "edge": "MITM, Fingerprinting"}
    for ds in DS:
        d = np.load(f"{C}/{ds}.npz")
        y = np.concatenate([d["ytr"], d["yva"], d["yte"]]); cnt = np.bincount(y)
        rows.append(f"{DS[ds]} & {SRC[ds]} {UNIT[ds]} & {len(y):,} & {d['Xtr'].shape[1]} & {len(cnt)-1} & "
                    f"{cnt.max()/cnt.min():.0f}:1 & {len(d['ytr']):,} / {len(d['yva']):,} / {len(d['yte']):,} \\\\")
        K = len(cnt); dd = d['Xtr'].shape[1]
        rows2.append(f"{DS[ds]} & {K} & {64+K} & {dd} / 1 & {cnt.max()/cnt.min():.0f}:1 & {ZH[ds].replace('_', '\\_')} \\\\")
    table("repro_datasets", "Datasets after preprocessing. \\emph{Source records} is the number of records available after removing exact duplicates (ToN-IoT, Edge-IIoTset) and the 18-flow FileDownload family (IoT-23); \\emph{Sampled} is the stratified sample used in all experiments (at least 400 records per class where available). IR = imbalance ratio (majority / minority class count).",
          "tab:class_dist", "@{}lrrrrrr@{}",
          "\\textbf{Dataset} & \\textbf{Source records} & \\textbf{Sampled} & \\textbf{Features} & \\textbf{Attack classes} & \\textbf{Max IR} & \\textbf{Train / val / test}",
          rows, resize=True)
    table("per_dataset_cfg", "Dataset-dependent configuration. $k$ is the number of classes (benign included) encoded in the one-hot conditioning vector; the generator input is the 64-dimensional latent vector concatenated with this code. All other hyperparameters are as in Table~\\ref{tab:hyperparams}.",
          "tab:per_dataset_cfg", "@{}lccccl@{}",
          "\\textbf{Dataset} & $\\boldsymbol{k}$ & \\textbf{$G$ input dim.} & \\textbf{$G$ / critic output dim.} & \\textbf{Max IR} & \\textbf{Zero-day classes withheld}",
          rows2, resize=True)

    # ---- baselines (IoT-23)
    order = ["noaug", "ros", "cw", "smote", "adasyn", "cvae", "vanilla", "cgan", "wgangp", "lw@1.0"]
    fam = {"noaug": "None", "ros": "Classical", "cvae": "Generative", "lw@1.0": "Proposed"}
    best = {m: max(order, key=lambda k: np.nanmean(vals(io, k, m)) if len(vals(io, k, m)) else -1) for m in ["acc", "f1", "eta"]}
    best["far"] = min(order, key=lambda k: np.nanmean(vals(io, k, "far")) if len(vals(io, k, "far")) else 1e9)
    rows = []
    for k in order:
        if k in ("ros", "cvae", "lw@1.0") and rows: rows.append("\\midrule")
        cells = [pm(vals(io, k, m), 3 if m == "eta" else 2, bold=(best[m] == k)) for m in ["acc", "f1", "far", "eta"]]
        rows.append(f"{fam.get(k, '')} & {NAMES[k]} & " + " & ".join(cells) + " \\\\")
    table("repro_baselines",
          f"Downstream IDS performance on IoT-23 with different imbalance-handling strategies ($\\alpha = 1.0$; mean $\\pm$ std over {nseeds['iot23']} seeds). F1 is macro-averaged; FAR is the fraction of benign flows flagged as attacks; $\\eta_{{\\text{{rare}}}}$ is Eq.~\\eqref{{eq:rare_class_metric}} over attack classes below 5\\% of the training data. Bold marks the best mean per column.",
          "tab:baselines", "@{}llcccc@{}",
          "\\textbf{Family} & \\textbf{Method} & \\textbf{Accuracy (\\%)} & \\textbf{Macro-F1 (\\%)} & \\textbf{FAR (\\%)} & $\\boldsymbol{\\eta_{\\text{rare}}}$",
          rows, resize=True)

    # ---- baselines on every dataset (macro-F1 and eta_rare)
    allk = ["noaug", "ros", "cw", "smote", "adasyn", "cvae", "cgan", "wgangp", "lw@1.0"]
    rows = []
    for m, lab, nd in [("f1", "Macro-F1 (\\%)", 2), ("eta", "$\\eta_{\\text{rare}}$", 3)]:
        rows.append(f"\\multicolumn{{{len(DS)+2}}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
        means = {ds: {k: (np.mean(vals(M[ds], k, m)) if len(vals(M[ds], k, m)) else np.nan) for k in allk} for ds in DS}
        ok = {ds: [k for k in allk if np.isfinite(means[ds][k])] for ds in DS}
        ranks = {ds: {k: r for r, k in enumerate(sorted(ok[ds], key=lambda k: -means[ds][k]), 1)} for ds in DS}
        for k in allk:
            cells = [pm(vals(M[ds], k, m), nd, bold=(max(ok[ds], key=lambda q: means[ds][q]) == k)) if k in ok[ds]
                     else "n/a$^\\dagger$" for ds in DS]
            mr = np.mean([ranks[ds][k] for ds in DS if k in ranks[ds]])
            rows.append(f"{NAMES[k]} & " + " & ".join(cells) + f" & {mr:.1f} \\\\")
            summ[f"rank|{m}|{k}"] = float(mr)
        if m == "f1": rows.append("\\midrule")
    table("repro_baselines_all",
          f"Imbalance-handling strategies on all four datasets under one protocol ($\\alpha = 1.0$ for every oversampler; mean $\\pm$ std over 5 seeds). Bold marks the best mean per dataset; the last column is the mean rank across the datasets on which the method ran (1 = best). $^\\dagger$ADASYN is undefined on Edge-IIoTset because for at least one attack class no sample has a majority-class neighbour, so its adaptive weights are undefined.",
          "tab:repro_baselines_all", "@{}l" + "c" * len(DS) + "c@{}",
          "\\textbf{Method} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS) + " & \\textbf{Mean rank}",
          rows, resize=True)

    # ---- synthetic quality on every dataset
    rows = []
    for ds in DS:
        for k in ["smote", "adasyn", "cvae", "cgan", "wgangp", "lw"]:
            q = lambda mm: np.array([r["quality"][k][mm] for r in M[ds] if k in r["quality"]], float)
            nm = NAMES[k] + (" (after ARS gate)" if k == "lw" else "")
            rows.append(f"{DS[ds] if k=='smote' else ''} & {nm} & {pm(q('mmd'),3)} & {pm(q('fid'),1)} & {pm(q('ars_pass'),1)} \\\\")
            summ[f"qall|{ds}|{k}"] = {mm: float(np.mean(q(mm))) if len(q(mm)) else None for mm in ["mmd", "fid", "ars_pass"]}
        if ds != LAST: rows.append("\\midrule")
    table("repro_quality_all", "Synthetic-data quality on all four datasets (mean $\\pm$ std over seeds; metrics as in Table~\\ref{tab:quality_metrics}).",
          "tab:repro_quality_all", "@{}llccc@{}",
          "\\textbf{Dataset} & \\textbf{Method} & \\textbf{MMD$^2$} $\\downarrow$ & \\textbf{FID} $\\downarrow$ & \\textbf{ARS pass (\\%)} $\\uparrow$",
          rows, size="\\scriptsize", resize=True)

    # ---- quality (IoT-23)
    q_order = ["smote", "adasyn", "cvae", "vanilla", "cgan", "wgangp", "lw"]
    def qv(k, m): return np.array([r["quality"][k][m] for r in io if k in r["quality"]], float)
    def tv(k): return np.array([r["gen"][k]["train_s"] / 60 for r in io if k in r["gen"]], float)
    rows = []
    for k in q_order:
        nm = NAMES["lw"] + " (after ARS gate)" if k == "lw" else NAMES[k]
        tt = pm(tv(k), 1) if k in io[0]["gen"] else "---"
        rows.append(f"{nm} & {pm(qv(k,'mmd'),3)} & {pm(qv(k,'fid'),1)} & {pm(qv(k,'ars_pass'),1)} & {pm(qv(k,'ars_mean'),3)} & {tt} \\\\")
    table("repro_quality",
          "Synthetic-data quality on IoT-23 (mean $\\pm$ std over seeds). MMD$^2$ is computed per augmented class on standardized features and averaged; FID uses the 128-dimensional penultimate activations of each seed's trained LW-PGWGAN critic; ARS pass rate is the share of the synthetic records used for augmentation with ARS $\\geq 0.80$. Training time is wall-clock on a 2-core CPU.",
          "tab:quality_metrics", "@{}lccccc@{}",
          "\\textbf{Method} & \\textbf{MMD$^2$} $\\downarrow$ & \\textbf{FID} $\\downarrow$ & \\textbf{ARS pass (\\%)} $\\uparrow$ & \\textbf{Mean ARS} $\\uparrow$ & \\textbf{Train (min)}",
          rows, resize=True)

    # ---- alpha sweep (IoT-23)
    rows = []
    for k, lab in [("noaug", "0 (no augmentation)"), ("lw@0.25", "0.25"), ("lw@0.5", "0.5"), ("lw@1.0", "1.0"), ("lw@2.0", "2.0")]:
        rows.append(f"{lab} & " + " & ".join(pm(vals(io, k, m), 3 if m == "eta" else 2) for m in ["acc", "prec", "rec", "f1", "far", "eta"]) + " \\\\")
    table("repro_alpha", "Effect of the synthetic-to-real ratio $\\alpha$ on IoT-23 (LW-PGWGAN-IDS; mean $\\pm$ std over seeds).",
          "tab:ids_performance", "@{}lcccccc@{}",
          "$\\boldsymbol{\\alpha}$ & \\textbf{Acc. (\\%)} & \\textbf{Prec. (\\%)} & \\textbf{Rec. (\\%)} & \\textbf{Macro-F1 (\\%)} & \\textbf{FAR (\\%)} & $\\boldsymbol{\\eta_{\\text{rare}}}$",
          rows, resize=True)

    # ---- ablation (IoT-23)
    def ap(k): return pm(np.array([r["quality"][k]["ars_pass"] for r in io if k in r["quality"]], float), 1)
    full = vals(io, "lw@1.0", "f1"); rows = [f"Full LW-PGWGAN-IDS & {pm(vals(io,'lw@1.0','acc'))} & {pm(full)} & --- & {pm(vals(io,'lw@1.0','eta'),3)} & {ap('lw')} \\\\"]
    for k in ["noprog", "nogp", "nofm", "nocond", "wgangp"]:
        f = vals(io, k, "f1"); dlt = np.mean(f) - np.mean(full)
        rows.append(f"{NAMES[k] if k!='wgangp' else 'WGAN-GP (no progressive, no FM)'} & {pm(vals(io,k,'acc'))} & {pm(f)} & ${dlt:+.2f}$ & {pm(vals(io,k,'eta'),3)} & {ap(k)} \\\\")
    table("repro_ablation", "Ablation on IoT-23 ($\\alpha = 1.0$; mean $\\pm$ std over seeds). $\\Delta$ is the change in mean macro-F1 relative to the full model; ARS pass is the share of the synthetic records used for augmentation with ARS $\\geq 0.80$.",
          "tab:ablation", "@{}lccccc@{}",
          "\\textbf{Configuration} & \\textbf{Accuracy (\\%)} & \\textbf{Macro-F1 (\\%)} & $\\boldsymbol{\\Delta}$\\textbf{F1 (pp)} & $\\boldsymbol{\\eta_{\\text{rare}}}$ & \\textbf{ARS pass (\\%)}",
          rows, resize=True)

    # ---- per-dataset
    rows = []
    for ds in DS:
        for k in ["noaug", "lw@1.0"]:
            rows.append(f"{DS[ds] if k=='noaug' else ''} & {NAMES[k]} & " + " & ".join(pm(vals(M[ds], k, m), 3 if m in ('eta', 'gini') else 2) for m in ["acc", "f1", "far", "eta", "gini"]) + " \\\\")
        if ds != LAST: rows.append("\\midrule")
    table("repro_perdataset", "Per-dataset (in-domain) results with and without LW-PGWGAN-IDS augmentation ($\\alpha = 1.0$; mean $\\pm$ std over seeds).",
          "tab:perdataset", "@{}llccccc@{}",
          "\\textbf{Dataset} & \\textbf{Method} & \\textbf{Accuracy (\\%)} & \\textbf{Macro-F1 (\\%)} & \\textbf{FAR (\\%)} & $\\boldsymbol{\\eta_{\\text{rare}}}$ & \\textbf{Gini}",
          rows, resize=True)

    # ---- zero-day
    rows = []
    for ds in DS:
        z = Z[ds]
        if not z: continue
        g = lambda k, m: np.array([r["runs"][k][m] for r in z], float)
        rows.append(f"{DS[ds]} & {', '.join(z[0]['held'])} & {pm(g('noaug','f1_unseen'),1)} & {pm(g('lw','f1_unseen'),1)} & "
                    f"{pm(g('noaug','f1_seen'),1)} & {pm(g('lw','f1_seen'),1)} & {pm(g('noaug','f1_open'),1)} & {pm(g('lw','f1_open'),1)} & {pm(g('noaug','unseen_rejected'),1)} & {pm(g('lw','unseen_rejected'),1)} \\\\")
    table("repro_zero",
          "Zero-day open-world results (two attack families withheld from all training and validation; a flow is rejected as \\emph{unknown} when the maximum ensemble probability is below 0.6; mean $\\pm$ std over seeds). Unseen F1 is the F1 of the unknown decision; seen F1 is macro-F1 over known classes on known-class test flows; open-set F1 (Eq.~\\eqref{eq:open_f1}) is macro-F1 over the known classes and the unknown category on all test flows.",
          "tab:zeroday", "@{}llcccccccc@{}",
          "& & \\multicolumn{2}{c}{\\textbf{Unseen F1 (\\%)}} & \\multicolumn{2}{c}{\\textbf{Seen F1 (\\%)}} & \\multicolumn{2}{c}{\\textbf{Open-set F1 (\\%)}} & \\multicolumn{2}{c}{\\textbf{Unseen rejected (\\%)}} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n\\textbf{Dataset} & \\textbf{Withheld} & \\textbf{Base} & \\textbf{LW} & \\textbf{Base} & \\textbf{LW} & \\textbf{Base} & \\textbf{LW} & \\textbf{Base} & \\textbf{LW}",
          rows, resize=True)

    # ---- per-class FAR / miss (IoT-23)
    cls = io[0]["classes"]
    rows = []
    for c in range(1, len(cls)):
        g = lambda k, m: np.array([100 * r["runs"][k][m][c] for r in io], float)
        rows.append(f"{cls[c].replace('&','\\&')} & {pm(g('noaug','far_c'))} & {pm(g('lw@1.0','far_c'))} & {pm(g('noaug','miss_c'),1)} & {pm(g('lw@1.0','miss_c'),1)} \\\\")
    s = ("\\begin{table}[htbp]\n\\centering\n\\caption{\\repro{Per-attack false alarm rate (FAR: share of flows of all other classes, including benign, predicted as this class) and miss rate ($1-$recall) on IoT-23 (\\%, mean $\\pm$ std over seeds).}}\n\\label{tab:far_per_class}\n\\small\n\\color{repro}\n"
         "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n& \\multicolumn{2}{c}{\\textbf{FAR (\\%)}} & \\multicolumn{2}{c}{\\textbf{Miss rate (\\%)}} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
         "\\textbf{Attack class} & \\textbf{Baseline} & \\textbf{LW-PGWGAN} & \\textbf{Baseline} & \\textbf{LW-PGWGAN} \\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{T}/far_per_class.tex", "w").write(s)

    # ---- cross-dataset
    names = ["iot23", "unsw", "ton"]; allnames = names
    def acc(meth, a, b): return np.array([r["acc"][f"{meth}|{a}|{b}"] for r in X], float)
    head = " & ".join(f"\\textbf{{{DS[n]}}}" for n in allnames)
    rows = []
    for meth, lab in [("noaug", "No augmentation"), ("lw", "LW-PGWGAN-IDS")]:
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
        for a in allnames:
            cells = [pm(acc(meth, a, b), 1) if a in names and b in names else "n/a" for b in allnames]
            rows.append(f"{DS[a]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule\n\\multicolumn{4}{@{}l}{\\textit{Domain shift: MMD$^2$ between benign traffic}} \\\\")
    for a in allnames:
        cells = []
        for b in allnames:
            if a == b: cells.append("---")
            elif a in names and b in names: cells.append(pm(np.array([r["mmd"][f"{a}|{b}"] for r in X]), 3))
            else: cells.append("n/a")
        rows.append(f"{DS[a]} & " + " & ".join(cells) + " \\\\")
    s = ("\\begin{table}[htbp]\n\\centering\n\\caption{\\repro{Cross-dataset transfer: binary (benign vs.\\ attack) accuracy (\\%, mean $\\pm$ std over seeds) when training on the row dataset and testing on the column dataset, on the seven connection-level features the three flow datasets share (duration, packets and payload bytes in each direction, TCP and UDP indicators; IoT-23 and ToN-IoT both use Zeek connection logs); the diagonal is in-domain. Edge-IIoTset records individual packets rather than connections, so it shares no flow features with the others and is not included. Bottom: MMD$^2$ between the benign traffic of each pair in a pooled standardized space.}}\n\\label{tab:transfer_matrix}\n\\small\n\\color{repro}\n"
         f"\\begin{{tabular}}{{@{{}}lccc@{{}}}}\n\\toprule\n\\textbf{{Train $\\downarrow$ / Test $\\rightarrow$}} & {head} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    open(f"{T}/cross_matrix.tex", "w").write(s)

    # ---- statistical tests
    tests = []
    def add(dsn, metric, comp, a, b): tests.append((dsn, metric, comp, a, b))
    for m, lab in [("acc", "Accuracy"), ("f1", "Macro-F1"), ("far", "FAR"), ("eta", "$\\eta_{\\text{rare}}$")]:
        add("IoT-23", lab, "LW vs.\\ no augmentation", vals(io, "lw@1.0", m), vals(io, "noaug", m))
    for k in ["wgangp", "smote", "ros", "cgan"]:
        add("IoT-23", "Macro-F1", f"LW vs.\\ {NAMES[k].split('~')[0]}", vals(io, "lw@1.0", "f1"), vals(io, k, "f1"))
    for k in ["noprog", "nogp", "nofm", "nocond"]:
        add("IoT-23", "Macro-F1", f"Full vs.\\ {NAMES[k].split(' (')[0]}", vals(io, "lw@1.0", "f1"), vals(io, k, "f1"))
    for ds in ["unsw", "ton", "edge"]:
        add(DS[ds], "Macro-F1", "LW vs.\\ no augmentation", vals(M[ds], "lw@1.0", "f1"), vals(M[ds], "noaug", "f1"))
        add(DS[ds], "Macro-F1", "LW vs.\\ SMOTE", vals(M[ds], "lw@1.0", "f1"), vals(M[ds], "smote", "f1"))
        add(DS[ds], "Macro-F1", "LW vs.\\ WGAN-GP", vals(M[ds], "lw@1.0", "f1"), vals(M[ds], "wgangp", "f1"))
    for ds in DS:
        if Z[ds]:
            add(DS[ds], "Unseen F1", "LW vs.\\ no augmentation", [r["runs"]["lw"]["f1_unseen"] for r in Z[ds]], [r["runs"]["noaug"]["f1_unseen"] for r in Z[ds]])
    res = [welch(a, b) for *_, a, b in tests]
    ps = np.array([r[5] for r in res]); order_ = np.argsort(ps); adj = np.empty_like(ps); prev = 0
    for i, j in enumerate(order_):
        prev = max(prev, min(1, (len(ps) - i) * ps[j])); adj[j] = prev
    rows = []
    for (dsn, metric, comp, a, b), (d, lo, hi, t, df, p), pa in zip(tests, res, adj):
        ptxt = "$<10^{-4}$" if pa < 1e-4 else f"{pa:.4f}" if pa < 0.01 else f"{pa:.3f}"
        rows.append(f"{dsn} & {metric} & {comp} & ${d:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & ${t:.2f}$ & {df:.1f} & {ptxt} \\\\")
    table("repro_stats", f"Statistical validation (Welch's $t$-test, {len(tests)} comparisons, Holm-adjusted $p$; $\\Delta$ in percentage points except $\\eta_{{\\text{{rare}}}}$).",
          "tab:stats", "@{}lllcccrc@{}",
          "\\textbf{Dataset} & \\textbf{Metric} & \\textbf{Comparison} & $\\boldsymbol{\\Delta}$ & \\textbf{95\\% CI} & $\\boldsymbol{t}$ & \\textbf{df} & $\\boldsymbol{p_{\\text{Holm}}}$",
          rows, size="\\scriptsize", resize=True)
    summ["stats"] = [(t[0], t[1], t[2], float(r[0]), float(r[1]), float(r[2]), float(p)) for t, r, p in zip(tests, res, adj)]

    # ---- summary numbers for the text
    for ds in DS:
        for k in ["noaug", "lw@1.0"]:
            for m in ["acc", "f1", "far", "eta"]:
                v = vals(M[ds], k, m); summ[f"{ds}|{k}|{m}"] = [float(np.mean(v)), float(np.std(v, ddof=1))] if len(v) else None
    for k in order + ["lw@0.25", "lw@0.5", "lw@2.0", "noprog", "nogp", "nofm", "nocond"]:
        v = vals(io, k, "f1"); summ[f"iot23|{k}|f1"] = [float(np.mean(v)), float(np.std(v, ddof=1))] if len(v) else None
    for k in q_order:
        summ[f"q|{k}"] = {m: float(np.mean(qv(k, m))) for m in ["mmd", "fid", "ars_pass", "ars_mean"]}
    for ds in DS:
        if Z[ds]:
            for k in ["noaug", "lw"]:
                for m in ["f1_unseen", "f1_seen"]:
                    summ[f"zero|{ds}|{k}|{m}"] = float(np.mean([r["runs"][k][m] for r in Z[ds]]))
    if X:
        for kk in X[0]["acc"]: summ[f"cross|{kk}"] = float(np.mean([r["acc"][kk] for r in X]))
    json.dump(summ, open(f"{R}/summary.json", "w"), indent=1)
    figures(io, Z, cls)
    efficiency(M); overview_figs(M)
    print("report written to", OUT)

def efficiency(M):
    E = json.load(open(f"{R}/efficiency.json")); F1 = json.load(open(f"{R}/members_f1_seed42.json"))
    rows = []
    for nm, lab in [("rf", "Random Forest (200 trees)"), ("hgb", "Hist.\\ gradient boosting"), ("mlp", "MLP (256--128)"), ("ensemble", "Weighted ensemble")]:
        e = E[nm]
        rows.append(f"{lab} & {e['latency_ms']:.2f} & {e['throughput']/1000:.1f} & {e['size_mb']:.1f} & "
                    + " & ".join(f"{F1[ds][nm]:.1f}" for ds in DS) + " \\\\")
    table("efficiency", f"Inference cost of the IDS on a 2-vCPU Intel Xeon (2.1\\,GHz) without GPU, IoT-23, seed 42. Latency is the mean time for one flow presented alone (2,000 calls; for the Random Forest it is dominated by thread-dispatch overhead); throughput is for the whole test split presented as one batch; size is the serialized model. The last four columns give each model's test macro-F1 (\\%, seed 42, no augmentation). The MLP needs {E['mlp_mflops']:.3f}\\,MFLOPs per flow (Eq.~\\eqref{{eq:flops}}; {E['mlp_params']:,} parameters). Peak resident memory of the whole measurement process, including training, was {E['peak_rss_mb']:.0f}\\,MB.",
          "tab:efficiency", "@{}lcccccccc@{}",
          "\\textbf{Model} & \\textbf{Latency (ms/flow)} & \\textbf{Throughput (k flows/s)} & \\textbf{Size (MB)} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS),
          rows, resize=True)
    rows = []
    for k in ["lw", "wgangp", "cgan", "cvae"]:
        cells = []
        for ds in DS:
            v = np.array([r["gen"][k]["train_s"] / 60 for r in M[ds] if k in r["gen"]], float)
            cells.append(pm(v, 1))
        rows.append(f"{NAMES[k]} & " + " & ".join(cells) + " \\\\")
    table("train_time", "Generator training time, including sampling and ARS scoring of the synthetic pool (minutes, mean $\\pm$ std over five seeds), on the same 2-vCPU CPU: 100 epochs of 10 iterations, each iteration being five critic updates and one generator update on batches of 256 (Section~\\ref{sec:training}).",
          "tab:train_time", "@{}lcccc@{}",
          "\\textbf{Generator} & " + " & ".join(f"\\textbf{{{DS[d]}}}" for d in DS), rows, size="\\small")
    return E


def overview_figs(M):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = ["noaug", "ros", "cw", "smote", "adasyn", "cvae", "cgan", "wgangp", "lw@1.0"]
    lab = ["None", "ROS", "Class wt.", "SMOTE", "ADASYN", "CVAE", "CGAN", "WGAN-GP", "LW-PGWGAN\n(initial)"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.2)); axs = axs.ravel()
    for ax, ds in zip(axs, DS):
        mu = []; sd = []
        for k in ks:
            v = vals(M[ds], k, "f1"); mu.append(np.mean(v) if len(v) else np.nan); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0)
        mu, sd = np.array(mu), np.array(sd)
        cols = ["#888888"] + ["#4c72b0"] * 4 + ["#55a868"] * 3 + ["#c44e52"]
        ax.bar(range(len(ks)), np.nan_to_num(mu), yerr=sd, color=cols, capsize=2)
        ax.axhline(mu[0], color="k", ls="--", lw=0.8)
        ok = np.isfinite(mu); lo, hi = np.nanmin(mu - sd), np.nanmax(mu + sd); pad = (hi - lo) * 0.6 + 0.2
        ax.set_ylim(lo - pad, hi + pad * 0.5)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=10)
        ax.set_title(DS[ds], fontsize=13); ax.tick_params(labelsize=10); ax.grid(axis="y", alpha=.3)
        for i in np.where(~ok)[0]: ax.text(i, lo - pad * 0.9, "n/a", ha="center", fontsize=9)
    axs[0].set_ylabel("Macro-F1 (%)", fontsize=11); axs[2].set_ylabel("Macro-F1 (%)", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{F}/detection_overview.pdf"); plt.close(fig)
    q = ["smote", "adasyn", "cvae", "cgan", "wgangp", "lw"]; ql = ["SMOTE", "ADASYN", "CVAE", "CGAN", "WGAN-GP", "LW-PGWGAN (initial)"]
    fig, axs = plt.subplots(3, 1, figsize=(9, 11))
    w = 0.8 / len(DS)
    for ax, (m, t, lg) in zip(axs, [("mmd", "MMD$^2$ (lower is better)", True), ("fid", "FID in critic embedding (lower is better)", True), ("ars_pass", "ARS pass rate, % (higher is better)", False)]):
        for j, ds in enumerate(DS):
            v = [np.mean([r["quality"][k][m] for r in M[ds] if k in r["quality"]]) if any(k in r["quality"] for r in M[ds]) else np.nan for k in q]
            ax.bar(np.arange(len(q)) + (j - 1.5) * w, np.nan_to_num(v), w, label=DS[ds])
        if lg: ax.set_yscale("symlog", linthresh=0.01 if m == "mmd" else 10)
        ax.set_xticks(range(len(q))); ax.set_xticklabels(ql, rotation=0, fontsize=11); ax.set_title(t, fontsize=12)
        ax.grid(axis="y", alpha=.3); ax.tick_params(labelsize=10)
    axs[0].legend(fontsize=10, ncol=4)
    fig.tight_layout(); fig.savefig(f"{F}/quality_overview.pdf"); plt.close(fig)


def figures(io, Z, cls):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = "#1a7f37"
    plt.rcParams.update({"font.size": 9})
    # confusion matrices
    labs = [c.replace("&", "\\&") for c in cls]
    panels = []
    for k, t in [("noaug", "(a) Baseline, no augmentation"), ("lw@1.0", "(b) LW-PGWGAN-IDS (initial design), $\\alpha=1.0$")]:
        cms = []
        for r in io:
            cm = np.array(r["runs"][k]["cm"], float); cms.append(cm / np.maximum(cm.sum(1, keepdims=True), 1))
        panels.append((t, np.mean(cms, 0), cls, cls))
    zi = [r for r in Z["iot23"] if r["seed"] == 42]
    if zi and "cm_open" in zi[0]["runs"]["lw"]:
        cm = np.array(zi[0]["runs"]["lw"]["cm_open"], float)
        held = zi[0]["held"]; K = len(cls)
        cols = [i for i in range(K) if cls[i] not in held] + [K]
        cm = cm[:, cols]; rowsum = cm.sum(1, keepdims=True); keep = rowsum[:, 0] > 0
        panels.append(("(c) Open world, initial design (seed 42)", cm[keep] / rowsum[keep],
                       [c for c, k_ in zip(cls + ["unknown"], keep) if k_], [cls[i] for i in cols[:-1]] + ["unknown"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 12)); axes = axes.ravel(); fig.subplots_adjust(hspace=0.42, wspace=0.3)
    if len(panels) < 4: axes[-1].axis("off")
    for ax, (t, cm, rl, cl) in zip(axes, panels):
        im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
        ax.set_title(t, fontsize=13, color=G)
        ax.set_xticks(range(len(cl))); ax.set_xticklabels(cl, rotation=60, ha="right", fontsize=10)
        ax.set_yticks(range(len(rl))); ax.set_yticklabels(rl, fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] >= 0.005:
                    ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if cm[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=list(axes[:3]), fraction=0.02)
    fig.savefig(f"{F}/confusion_matrices.pdf", bbox_inches="tight"); plt.close(fig)

    # real vs synthetic
    d = np.load(f"{C}/iot23.npz"); feats = [str(f) for f in d["features"]]
    S = np.load(f"{R}/samples_iot23_42.npz")
    X, y = d["Xtr"], d["ytr"]
    rare = sorted([int(c) for c in S.files], key=lambda c: (y == c).sum())[:3]
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.decomposition import PCA
    from scipy.stats import gaussian_kde
    rf = RandomForestClassifier(100, n_jobs=2, random_state=0).fit(X, y)
    cont = [j for j in np.argsort(rf.feature_importances_)[::-1] if len(np.unique(X[:, j])) > 10][:6]
    fig = plt.figure(figsize=(11, 11)); gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 0.12, 1.0, 1.0])
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    for k, j in enumerate(cont):
        ax = fig.add_subplot(gs[k // 3, k % 3])
        for ci, c in enumerate(rare):
            for data, ls in [(X[y == c, j], "-"), (S[str(c)][:, j], "--")]:
                if len(data) > 3 and data.std() > 1e-6:
                    lo, hi = np.percentile(np.concatenate([X[y == c, j], S[str(c)][:, j]]), [0.5, 99.5])
                    gx = np.linspace(lo, hi, 200)
                    try: ax.plot(gx, gaussian_kde(data)(gx), ls, color=colors[ci], lw=1.3)
                    except Exception: pass
        ax.set_title(feats[j].replace("_", " "), fontsize=11); ax.tick_params(labelsize=9)
    ax = fig.add_subplot(gs[3:, :])
    mr = np.isin(y, rare)
    pca = PCA(2, random_state=0).fit(X[mr])
    for ci, c in enumerate(rare):
        A = pca.transform(X[y == c]); B = pca.transform(S[str(c)][:800])
        ax.scatter(A[:, 0], A[:, 1], s=5, c=colors[ci], alpha=.55, label=f"{cls[c]} real")
        ax.scatter(B[:, 0], B[:, 1], s=7, c=colors[ci], alpha=.55, marker="x", label=f"{cls[c]} synthetic")
    ax.set_title("(b) PCA of real (dots) vs. synthetic (crosses)", fontsize=12, color=G); ax.legend(fontsize=10, markerscale=2.5)
    fig.text(0.02, 0.98, "(a) Densities of the six most important continuous features: solid = real, dashed = synthetic (standardized units)",
             fontsize=11, color=G, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{F}/real_vs_synthetic.pdf", bbox_inches="tight"); plt.close(fig)

    # training curves (LW, IoT-23)
    fig, axs = plt.subplots(2, 1, figsize=(9, 8))
    logs = [np.array(r["gen"]["lw"]["log"]) for r in io]
    L = min(len(l) for l in logs)
    ep = logs[0][:L, 0]
    for ax, col, lab in [(axs[0], 3, "Wasserstein estimate $\\mathbb{E}[D(x)]-\\mathbb{E}[D(\\tilde{x})]$"), (axs[1], 2, "Critic loss (incl. gradient penalty)")]:
        Mv = np.vstack([l[:L, col] for l in logs]); mu, sd = Mv.mean(0), Mv.std(0, ddof=1)
        ax.plot(ep, mu, color=G); ax.fill_between(ep, mu - sd, mu + sd, color=G, alpha=.2)
        for l in logs:
            ph = l[:L, 4];
            for b in np.where(np.diff(ph) != 0)[0]: ax.axvline(ep[b + 1], ls="--", color="gray", lw=.8)
            break
        ax.set_xlabel("Epoch", fontsize=11); ax.set_title(lab, fontsize=12); ax.grid(alpha=.3); ax.tick_params(labelsize=10)
    fig.tight_layout(); fig.savefig(f"{F}/repro_training_loss.pdf"); plt.close(fig)


if __name__ == "__main__":
    main()
