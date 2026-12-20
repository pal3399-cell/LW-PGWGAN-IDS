"""Green LaTeX tables for LW-PGWGAN-IDS+ results (few-shot, standard, zero-day, diagnostics, stats)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import welch, pm
R = os.environ.get("RESDIR", "./results")
OUT = sys.argv[1] if len(sys.argv) > 1 else "./build"
T = f"{OUT}/tables"; os.makedirs(T, exist_ok=True)
DS = {"iot23": "IoT-23", "unsw": "UNSW-NB15", "veremi": "VeReMi"}
NM = {"noaug": "No augmentation", "cw": "Class weighting", "ros": "Random oversampling", "smote": "SMOTE", "smote_val": "SMOTE ($\\alpha$ tuned on validation)",
      "adasyn": "ADASYN", "cvae": "Conditional VAE", "cgan": "CGAN", "wgangp": "WGAN-GP",
      "lw": "LW-PGWGAN-IDS (as specified)", "plus": "\\textbf{LW-PGWGAN-IDS+ (improved)}"}


def L(regime, ds):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{R}/plus_{regime}_{ds}_*.json"))]


def v(runs, k, m="f1"):
    return np.array([r["runs"][k][m] for r in runs if k in r["runs"] and m in r["runs"][k]], float)


def tab(name, cap, label, cols, head, rows, size="\\small"):
    s = (f"\\begin{{table}}[htbp]\n\\centering\n\\caption{{\\repro{{{cap}}}}}\n\\label{{{label}}}\n{size}\n\\color{{repro}}\n"
         f"\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    open(f"{T}/{name}.tex", "w").write(s)


def comparison(regime, methods, extra_lw=None):
    data = {ds: L(regime, ds) for ds in DS}
    if extra_lw:  # take LW (as specified) from the earlier main runs
        for ds in DS:
            main = {json.load(open(f))["seed"]: json.load(open(f)) for f in glob.glob(f"{R}/main_{ds}_*.json")}
            for r in data[ds]:
                if r["seed"] in main: r["runs"]["lw"] = main[r["seed"]]["runs"]["lw@1.0"]
    rows = []
    for m in methods:
        cells = []
        for ds in DS:
            for met, nd in [("f1", 2), ("eta", 3)]:
                x = v(data[ds], m, met)
                allm = [np.nanmean(v(data[ds], mm, met)) for mm in methods if len(v(data[ds], mm, met))]
                best = len(x) and not np.isnan(np.nanmean(x)) and np.isclose(np.nanmean(x), np.nanmax(allm))
                cells.append(pm(x, nd, bold=bool(best)) if len(x) else "---")
        rows.append(f"{NM[m]} & " + " & ".join(cells) + " \\\\")
        if m in ("noaug", "adasyn", "wgangp", "lw") and m != methods[-1]: rows.append("\\midrule")
    return data, rows


def main():
    head = (" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{\\textbf{{{DS[d]}}}}}" for d in DS) + " \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n\\textbf{Method}" +
            " & \\textbf{Macro-F1 (\\%)} & $\\boldsymbol{\\eta_{\\text{rare}}}$" * 3)
    few, rows = comparison("fewshot", ["noaug", "cw", "ros", "smote", "smote_val", "adasyn", "cvae", "cgan", "wgangp", "lw", "plus"])
    n = len(few["iot23"])
    tab("plus_fewshot", f"Few-shot regime: every attack class is limited to {50} labelled training records (benign traffic and the validation and test splits are unchanged). Macro-F1 and rare-class efficacy, mean $\\pm$ std over {n} seeds; bold marks the best mean per column.",
        "tab:plus_fewshot", "@{}lcccccc@{}", head, rows)
    std, rows = comparison("standard", ["noaug", "cw", "ros", "smote", "smote_val", "adasyn", "lw", "plus"], extra_lw=True)
    tab("plus_standard", f"Standard regime (full training data). Macro-F1 and rare-class efficacy, mean $\\pm$ std over {len(std['iot23'])} seeds; bold marks the best mean per column. LW-PGWGAN-IDS (as specified) is taken from Table~\\ref{{tab:repro_perdataset}}.",
        "tab:plus_standard", "@{}lcccccc@{}", head, rows)
    # zero-day
    zrows = []
    for ds in DS:
        z = L("zero", ds)
        if not z: continue
        for k, lab in [("noaug", "No augmentation (max-probability)"), ("noaug+dist", "No augmentation + distance rejection"),
                       ("plus_nodist", "LW-PGWGAN-IDS+ (generated unknowns)"), ("plus", "\\textbf{LW-PGWGAN-IDS+ (generated unknowns + distance)}")]:
            zrows.append(f"{DS[ds] if k=='noaug' else ''} & {lab} & {pm(v(z,k,'f1_unseen'),1)} & {pm(v(z,k,'f1_seen'),1)} & "
                         f"{pm(v(z,k,'unseen_rejected'),1)} & {pm(v(z,k,'seen_rejected'),1)} \\\\")
        if ds != "veremi": zrows.append("\\midrule")
    tab("plus_zero", "Zero-day open-world results with the improved open-set component (same withheld families as Table~\\ref{tab:repro_zero}; mean $\\pm$ std over seeds).",
        "tab:plus_zero", "@{}llcccc@{}",
        "\\textbf{Dataset} & \\textbf{Method} & \\textbf{Unseen F1 (\\%)} & \\textbf{Seen F1 (\\%)} & \\textbf{Unseen rejected (\\%)} & \\textbf{Seen rejected (\\%)}", zrows)
    # diagnostics
    drows = []
    for ds in DS:
        main = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/main_{ds}_*.json"))]
        old = [np.mean([x for x in r["gen"]["lw"]["raw_ars_pass"].values() if x is not None]) for r in main]
        for reg in ["standard", "fewshot"]:
            rs = L(reg, ds)
            if not rs: continue
            new = [np.mean(list(r["info"]["plus"]["ars_pass_raw"].values())) for r in rs]
            al = [r["info"]["plus"]["alpha"] for r in rs]
            inc = [len(r["info"]["plus"]["include"]) for r in rs]
            ntot = len(rs[0]["info"]["plus"]["kept"])
            drows.append(f"{DS[ds]} & {reg} & {pm(np.array(old),1) if reg=='standard' else '---'} & {pm(np.array(new),1)} & "
                         f"{', '.join(str(a) for a in al)} & {np.mean(inc):.1f} / {ntot} \\\\")
    tab("plus_diag", "Generator diagnostics. Raw ARS pass rate: share of generated records with ARS $\\geq 0.80$ before any filtering (mean over attack classes and seeds). $\\alpha$: ratio selected on the validation split for each of the five seeds (0 = augmentation rejected). Included: mean number of attack classes whose synthetic records were kept, out of the augmentable classes.",
        "tab:plus_diag", "@{}llcccc@{}",
        "\\textbf{Dataset} & \\textbf{Regime} & \\textbf{ARS pass, as specified (\\%)} & \\textbf{ARS pass, improved (\\%)} & \\textbf{Selected $\\alpha$ per seed} & \\textbf{Included classes}", drows)
    # stats
    tests = []
    for ds in DS:
        for reg, data in [("Few-shot", few[ds]), ("Standard", std[ds])]:
            cand = [m for m in ["noaug", "cw", "ros", "smote", "smote_val", "adasyn", "cvae", "cgan", "wgangp", "lw"] if len(v(data, m))]
            if not cand or not len(v(data, "plus")): continue
            bestb = max(cand, key=lambda m: np.mean(v(data, m)))
            tests.append((DS[ds], reg, "Macro-F1", f"+ vs.\\ {NM[bestb]} (best baseline)", v(data, "plus"), v(data, bestb)))
            tests.append((DS[ds], reg, "Macro-F1", "+ vs.\\ no augmentation", v(data, "plus"), v(data, "noaug")))
            tests.append((DS[ds], reg, "Macro-F1", "+ vs.\\ LW-PGWGAN-IDS as specified", v(data, "plus"), v(data, "lw")))
        z = L("zero", ds)
        if z:
            tests.append((DS[ds], "Zero-day", "Unseen F1", "+ vs.\\ no augmentation", v(z, "plus", "f1_unseen"), v(z, "noaug", "f1_unseen")))
            tests.append((DS[ds], "Zero-day", "Unseen F1", "+ vs.\\ no aug.\\ + distance", v(z, "plus", "f1_unseen"), v(z, "noaug+dist", "f1_unseen")))
    tests = [t for t in tests if len(t[4]) > 1 and len(t[5]) > 1]
    res = [welch(a, b) for *_, a, b in tests]
    ps = np.array([r[5] for r in res]); o = np.argsort(ps); adj = np.empty_like(ps); prev = 0
    for i, j in enumerate(o): prev = max(prev, min(1, (len(ps) - i) * ps[j])); adj[j] = prev
    rows = []
    for (dsn, reg, met, comp, a, b), (dd, lo, hi, t, df, p), pa in zip(tests, res, adj):
        pt = "$<10^{-4}$" if pa < 1e-4 else f"{pa:.4f}" if pa < 0.01 else f"{pa:.3f}"
        rows.append(f"{dsn} & {reg} & {met} & LW-PGWGAN-IDS{comp} & ${dd:+.2f}$ & $[{lo:+.2f}, {hi:+.2f}]$ & {pt} \\\\")
    tab("plus_stats", f"Significance of the improved method's differences (Welch's $t$-test, Holm correction over {len(tests)} comparisons; $\\Delta$ in percentage points; positive favours LW-PGWGAN-IDS+).",
        "tab:plus_stats", "@{}llllccc@{}",
        "\\textbf{Dataset} & \\textbf{Regime} & \\textbf{Metric} & \\textbf{Comparison} & $\\boldsymbol{\\Delta}$ & \\textbf{95\\% CI} & $\\boldsymbol{p_{\\text{Holm}}}$", rows, size="\\scriptsize")
    summ = {"tests": [(t[0], t[1], t[2], t[3], float(r[0]), float(r[1]), float(r[2]), float(p)) for t, r, p in zip(tests, res, adj)]}
    for reg, data in [("fewshot", few), ("standard", std)]:
        for ds in DS:
            for m in ["noaug", "cw", "ros", "smote", "smote_val", "adasyn", "cvae", "cgan", "wgangp", "lw", "plus"]:
                x = v(data[ds], m)
                if len(x): summ[f"{reg}|{ds}|{m}"] = [float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0]
    for ds in DS:
        for k in ["noaug", "noaug+dist", "plus_nodist", "plus"]:
            z = L("zero", ds)
            for m in ["f1_unseen", "f1_seen", "unseen_rejected", "seen_rejected"]:
                x = v(z, k, m)
                if len(x): summ[f"zero|{ds}|{k}|{m}"] = float(x.mean())
    json.dump(summ, open(f"{R}/summary_plus.json", "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
