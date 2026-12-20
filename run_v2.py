"""LW-PGWGAN-IDS v2: full evaluation (closed-world and zero-day), same splits and seeds as run.py.
Design fixed on validation data before any test evaluation:
  closed world: GANPlus generator (typed heads, normalized FM, val-MMD checkpoint) + critic filter,
                per-class augmentation accepted only if it raises validation macro-F1 by > 0.2 pp
  zero day    : generated off-manifold records as an explicit 'unknown' class
"""
import json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import run
from run import load, targets, fit_eval, ZERO
from models import Ensemble
from plus import GANPlus
from metrics import detection
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
R = os.environ.get("RESDIR", "./results_v2"); os.makedirs(R, exist_ok=True)
EP = 100


def job_main(ds, seed):
    out = f"{R}/main_{ds}_{seed}.json"
    if os.path.exists(out): return
    t0 = time.time()
    d = load(ds); X, y = d["Xtr"], d["ytr"]; K = len(d["classes"])
    aug, need = targets(y, d["classes"])
    g = GANPlus(d, X.shape[1], K, seed, epochs=EP, iters=10).fit(X, y, d["Xva"], d["yva"], aug)
    pools = {c: g.filtered_pool(c, need[1.0][c], d["Xva"], d["yva"])[0] for c in aug}
    def mf(e): return 100 * f1_score(d["yva"], e.predict(d["Xva"]), average="macro", labels=list(range(K)), zero_division=0)
    e0 = Ensemble(seed).fit(X, y, d["Xva"], d["yva"], K); best = mf(e0); best_e = e0
    fv = f1_score(d["yva"], e0.predict(d["Xva"]), average=None, labels=list(range(K)), zero_division=0)
    cnt = np.bincount(y, minlength=K); sel = []
    for c in sorted(aug, key=lambda c: cnt[c]):
        if fv[c] >= 0.99 or len(pools[c]) == 0: continue
        cand = sel + [c]
        Xa = np.vstack([X] + [pools[k] for k in cand]).astype(np.float32)
        ya = np.concatenate([y] + [np.full(len(pools[k]), k) for k in cand])
        e = Ensemble(seed).fit(Xa, ya, d["Xva"], d["yva"], K); v = mf(e)
        if v > best + 0.2: best, best_e, sel = v, e, cand
    p = best_e.predict(d["Xte"])
    r = detection(d["yte"], p, train_y=y, K=K)
    res = dict(ds=ds, seed=seed, selected=[d["classes"][c] for c in sel], val_f1=best,
               pool={d["classes"][c]: int(len(pools[c])) for c in aug}, run=r, minutes=(time.time() - t0) / 60)
    json.dump(res, open(out, "w")); print(f"[main {ds} {seed}] f1 {r['f1']:.2f} sel={res['selected']} {res['minutes']:.1f}min", flush=True)


def job_zero(ds, seed):
    out = f"{R}/zero_{ds}_{seed}.json"
    if os.path.exists(out): return
    d = load(ds); K = len(d["classes"])
    held = [d["classes"].index(c) for c in ZERO[ds]]; known = [c for c in range(K) if c not in held]
    mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known)
    X, y, Xv, yv = d["Xtr"][mtr], d["ytr"][mtr], d["Xva"][mva], d["yva"][mva]
    yte = d["yte"]; unseen = np.isin(yte, held)
    aug, need = targets(y, d["classes"])
    nn = NearestNeighbors(n_neighbors=5).fit(X)
    kd = lambda Z: nn.kneighbors(Z, 5)[0][:, -1]
    tau = np.percentile(kd(Xv), 95)
    dte = kd(d["Xte"])
    def ev(P, extra=None, dist=False):
        p = P[:, :K].argmax(1); rej = P[:, :K].max(1) < 0.6
        if extra is not None: rej |= extra
        if dist: rej |= dte > tau
        pu = np.where(rej, -1, p)
        return dict(f1_unseen=100 * f1_score(unseen, pu == -1, zero_division=0),
                    f1_seen=100 * f1_score(yte[~unseen], pu[~unseen], labels=known, average="macro", zero_division=0),
                    f1_open=100 * f1_score(np.where(unseen, -1, yte), pu, labels=known + [-1], average="macro", zero_division=0),
                    unseen_rejected=100 * float(rej[unseen].mean()), seen_rejected=100 * float(rej[~unseen].mean()))
    e = Ensemble(seed).fit(X, y, Xv, yv, K); P = e.proba(d["Xte"])
    res = {"ds": ds, "seed": seed, "held": ZERO[ds], "runs": {"base": ev(P), "base+dist": ev(P, dist=True)}}
    g = GANPlus(d, X.shape[1], K, seed, epochs=EP, iters=10).fit(X, y, Xv, yv, aug)
    U = g.unknown_samples(max(500, len(X) // 10), Xv, yv, known)
    Xa = np.vstack([X, U]).astype(np.float32); ya = np.concatenate([y, np.full(len(U), K)])
    e2 = Ensemble(seed).fit(Xa, ya, Xv, yv, K + 1); P2 = e2.proba(d["Xte"])
    res["runs"]["v2"] = ev(P2, P2[:, K] >= P2[:, :K].max(1))
    res["n_unknown"] = int(len(U))
    json.dump(res, open(out, "w")); print(f"[zero {ds} {seed}] base {res['runs']['base']['f1_unseen']:.1f} v2 {res['runs']['v2']['f1_unseen']:.1f}", flush=True)


if __name__ == "__main__":
    SEEDS = [42, 123, 456, 789, 1024]
    for ds in ["iot23", "unsw", "ton", "edge"]:
        for s in SEEDS: job_zero(ds, s)
    for ds in ["iot23", "unsw", "ton", "edge"]:
        for s in SEEDS: job_main(ds, s)
