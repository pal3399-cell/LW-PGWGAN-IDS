"""Post-processing of the generated tables: names of the three designs as used in the manuscript.
Run after report.py, report_v2.py and report_v3.py:  python rename_tables.py <manuscript folder>/tables"""
import glob, re, sys
P = "(Proposed Work)"
for f in glob.glob(f"{sys.argv[1]}/*.tex"):
    s = o = open(f).read()
    s = s.replace("LW-PGWGAN-IDS v3", f"LW-PGWGAN-IDS {P}").replace("LW-PGWGAN-IDS v2", "LW-PGWGAN-IDS (intermediate design)")
    s = s.replace("LW-PGWGAN-IDS (original design)", "LW-PGWGAN-IDS (initial design)")
    s = re.sub(r"LW-PGWGAN-IDS(?! \()", "LW-PGWGAN-IDS (initial design)", s)
    s = re.sub(r"\\textbf\{LW-PGWGAN\}", r"\\textbf{LW-PGWGAN (initial)}", s)
    s = s.replace("v3 detector only", "Proposed detector only").replace("v3 detector, no generated unknowns", "Proposed detector, no generated unknowns")
    s = re.sub(r"\bv3\b", "the proposed method", s); s = re.sub(r"\bv2\b", "the intermediate design", s)
    s = s.replace("The rejection rule of the proposed method", "The rejection rule of the proposed method")
    s = s.replace("LW-PGWGAN-IDS (after ARS gate)", "LW-PGWGAN-IDS (initial design, after ARS gate)")
    s = s.replace("the intermediate design vs.", "Intermediate design vs.").replace("\\textbf{the intermediate design}", "\\textbf{Intermediate design}")
    s = s.replace("the proposed method better", "Proposed better")
    if s != o: open(f, "w").write(s)
