"""LW-PGWGAN-IDS v3, zero day. Rejection rule chosen by a pseudo-zero-day on validation:
the rarest known attack class is hidden from training, candidate rules are scored on validation (open-set F1),
and the best rule is applied to the model trained on all known classes. No real unseen-attack data is used for selection."""
import json, os, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from run import load, targets, ZERO
from plus import GANPlus
from v3lib import BoostEnsemble
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
R = os.environ.get("RESDIR", "./results_v32")
NP = int(os.environ.get("NPSEUDO", 2)); os.makedirs(R, exist_ok=True)
RULES = ["conf", "unk+conf", "dist+conf", "unk+dist+conf"]
# v3.1: the confidence threshold and distance percentile are also chosen on the pseudo-zero-day (0 = no rejection)
GRID = [(u, c, q) for u in (False, True) for c in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8) for q in (None, 90, 95, 99)]
name = lambda g: f"unk={int(g[0])},conf={g[1]},dist={g[2]}"


def build(d, X, y, Xv, yv, known, K, seed):
    """Train GAN on the given known classes, generate unknowns, train the boosting ensemble on known + unknown (label K)."""
    aug, _ = targets(y, d["classes"])
    g = GANPlus(d, X.shape[1], K, seed, epochs=100, iters=10).fit(X, y, Xv, yv, aug)
    U = g.unknown_samples(max(500, len(X) // 10), Xv, yv, known)
    Xa = np.vstack([X, U]).astype(np.float32); ya = np.concatenate([y, np.full(len(U), K)])
    e = BoostEnsemble(seed).fit(Xa, ya, Xv, yv)
    nn = NearestNeighbors(n_neighbors=5).fit(X); dv = nn.kneighbors(Xv, 5)[0][:, -1]; tau = {q: np.percentile(dv, q) for q in (90, 95, 99)}
    return e, nn, tau, len(U)


def feats(e, nn, Z, K):
    return e.proba(Z, K + 1), nn.kneighbors(Z, 5)[0][:, -1]


def decide_g(F, tau, K, g):
    P, dz = F; u, c, q = g; p = P[:, :K].argmax(1); rej = P[:, :K].max(1) < c
    if u: rej |= P[:, K] >= P[:, :K].max(1)
    if q is not None: rej |= dz > tau[q]
    return np.where(rej, -1, p), rej


def decide(e, nn, tau, Z, K, rule):
    return decide_g(feats(e, nn, Z, K), tau, K, ("unk" in rule, 0.6, 95 if "dist" in rule else None))


def scores(pu, rej, yt, unseen, known):
    return dict(f1_unseen=100 * f1_score(unseen, pu == -1, zero_division=0),
                f1_seen=100 * f1_score(yt[~unseen], pu[~unseen], labels=known, average="macro", zero_division=0),
                f1_open=100 * f1_score(np.where(unseen, -1, yt), pu, labels=known + [-1], average="macro", zero_division=0),
                unseen_rejected=100 * float(rej[unseen].mean()), seen_rejected=100 * float(rej[~unseen].mean()))


def job(ds, seed):
    out = f"{R}/zero_{ds}_{seed}.json"
    if os.path.exists(out): return
    t0 = time.time(); d = load(ds); K = len(d["classes"])
    held = [d["classes"].index(c) for c in ZERO[ds]]; known = [c for c in range(K) if c not in held]
    mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known)
    X, y, Xv, yv = d["Xtr"][mtr], d["ytr"][mtr], d["Xva"][mva], d["yva"][mva]
    # pseudo-zero-day: hide the rarest known attack class
    # v3.2: several pseudo-zero-days (the NP rarest known attack classes, hidden one at a time); rule chosen by mean open-set F1
    cnt = np.bincount(y, minlength=K); pss = sorted([c for c in known if c != 0 and cnt[c] > 0], key=lambda c: cnt[c])[:NP]
    sel = {name(g): [] for g in GRID}
    for ps in pss:
        k2 = [c for c in known if c != ps]; m2, mv2 = np.isin(y, k2), np.isin(yv, k2)
        e, nn, tau, _ = build(d, X[m2], y[m2], Xv[mv2], yv[mv2], k2, K, seed); Fv = feats(e, nn, Xv, K)
        for g in GRID:
            pu, rej = decide_g(Fv, tau, K, g); sel[name(g)].append(scores(pu, rej, yv, yv == ps, k2)["f1_open"])
    sel = {k: float(np.mean(v)) for k, v in sel.items()}; ps = pss[0]
    gbest = max(GRID, key=lambda g: sel[name(g)]); rule = name(gbest)
    # final model on all known classes
    e, nn, tau, nU = build(d, X, y, Xv, yv, known, K, seed)
    yt = d["yte"]; unseen = np.isin(yt, held); res = {"ds": ds, "seed": seed, "pseudo": [d["classes"][c] for c in pss], "selection": sel, "rule": rule, "runs": {}}
    Ft = feats(e, nn, d["Xte"], K)
    for r in RULES:
        pu, rej = decide_g(Ft, tau, K, ("unk" in r, 0.6, 95 if "dist" in r else None)); res["runs"][r] = scores(pu, rej, yt, unseen, known)
    pu, rej = decide_g(Ft, tau, K, (False, 0.0, None)); res["runs"]["none"] = scores(pu, rej, yt, unseen, known)
    pu, rej = decide_g(Ft, tau, K, gbest); res["runs"]["v3"] = scores(pu, rej, yt, unseen, known); res["n_unknown"] = nU; res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(out, "w"))
    print(f"[v3.2zero {ds} {seed}] rule={rule} unseen {res['runs']['v3']['f1_unseen']:.1f} open {res['runs']['v3']['f1_open']:.1f} {res['minutes']:.1f}min", flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["edge", "iot23", "unsw", "ton"]):
        for s in [int(x) for x in os.environ.get("SEEDS", "42,123,456,789,1024").split(",")]: job(ds, s)
