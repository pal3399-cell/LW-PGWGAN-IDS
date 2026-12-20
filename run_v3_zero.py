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
R = os.environ.get("RESDIR", "./results_v3"); os.makedirs(R, exist_ok=True)
RULES = ["conf", "unk+conf", "dist+conf", "unk+dist+conf"]


def build(d, X, y, Xv, yv, known, K, seed):
    """Train GAN on the given known classes, generate unknowns, train the boosting ensemble on known + unknown (label K)."""
    aug, _ = targets(y, d["classes"])
    g = GANPlus(d, X.shape[1], K, seed, epochs=100, iters=10).fit(X, y, Xv, yv, aug)
    U = g.unknown_samples(max(500, len(X) // 10), Xv, yv, known)
    Xa = np.vstack([X, U]).astype(np.float32); ya = np.concatenate([y, np.full(len(U), K)])
    e = BoostEnsemble(seed).fit(Xa, ya, Xv, yv)
    nn = NearestNeighbors(n_neighbors=5).fit(X); tau = np.percentile(nn.kneighbors(Xv, 5)[0][:, -1], 95)
    return e, nn, tau, len(U)


def decide(e, nn, tau, Z, K, rule):
    P = e.proba(Z, K + 1); p = P[:, :K].argmax(1); rej = P[:, :K].max(1) < 0.6
    if "unk" in rule: rej |= P[:, K] >= P[:, :K].max(1)
    if "dist" in rule: rej |= nn.kneighbors(Z, 5)[0][:, -1] > tau
    return np.where(rej, -1, p), rej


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
    cnt = np.bincount(y, minlength=K); ps = min([c for c in known if c != 0 and cnt[c] > 0], key=lambda c: cnt[c])
    k2 = [c for c in known if c != ps]; m2, mv2 = np.isin(y, k2), np.isin(yv, k2)
    e, nn, tau, _ = build(d, X[m2], y[m2], Xv[mv2], yv[mv2], k2, K, seed)
    sel = {}
    for rule in RULES:
        pu, rej = decide(e, nn, tau, Xv, K, rule); sel[rule] = scores(pu, rej, yv, yv == ps, k2)["f1_open"]
    rule = max(RULES, key=lambda r: sel[r])
    # final model on all known classes
    e, nn, tau, nU = build(d, X, y, Xv, yv, known, K, seed)
    yt = d["yte"]; unseen = np.isin(yt, held); res = {"ds": ds, "seed": seed, "pseudo": d["classes"][ps], "selection": sel, "rule": rule, "runs": {}}
    for r in RULES:
        pu, rej = decide(e, nn, tau, d["Xte"], K, r); res["runs"][r] = scores(pu, rej, yt, unseen, known)
    res["runs"]["v3"] = res["runs"][rule]; res["n_unknown"] = nU; res["minutes"] = (time.time() - t0) / 60
    json.dump(res, open(out, "w"))
    print(f"[v3zero {ds} {seed}] rule={rule} unseen {res['runs']['v3']['f1_unseen']:.1f} open {res['runs']['v3']['f1_open']:.1f} {res['minutes']:.1f}min", flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["edge", "iot23", "unsw", "ton"]):
        for s in [42, 123, 456, 789, 1024]: job(ds, s)
