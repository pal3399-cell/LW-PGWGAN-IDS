"""Ablation for v3.1 zero day: the same pseudo-zero-day rule selection (confidence threshold and distance percentile,
no unknown class) applied to detectors trained WITHOUT generated unknowns: the boosting ensemble, XGBoost, LightGBM."""
import json, os, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
from run import load, ZERO
from v3lib import BoostEnsemble
import xgboost as xgb, lightgbm as lgb
def models(seed, K):
    return {"xgboost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9,
                                         tree_method="hist", n_jobs=2, random_state=seed, early_stopping_rounds=30, eval_metric="mlogloss"),
            "lightgbm": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9, subsample_freq=1,
                                           colsample_bytree=0.9, n_jobs=2, random_state=seed, verbose=-1)}
def fit(name, m, X, y, Xv, yv):
    classes = np.unique(y); mp = {c: i for i, c in enumerate(classes)}; yy = np.array([mp[c] for c in y])
    vm = np.isin(yv, classes); yvv = np.array([mp[c] for c in yv[vm]])
    if name == "xgboost": m.fit(X, yy, eval_set=[(Xv[vm], yvv)], verbose=False)
    else: m.fit(X, yy, eval_set=[(Xv[vm], yvv)], callbacks=[lgb.early_stopping(30, verbose=False)])
    return m, classes
from run_v31_zero import scores
from sklearn.neighbors import NearestNeighbors
R = os.environ.get("RESDIR", "./results_v31")
GRID = [(c, q) for c in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8) for q in (None, 90, 95, 99)]


class Wrap:
    def __init__(s, m, cl): s.m, s.cl = m, cl
    def proba(s, X, K): P = np.zeros((len(X), K)); P[:, s.cl] = s.m.predict_proba(X); return P


def train(kind, X, y, Xv, yv, seed):
    if kind == "boost": return BoostEnsemble(seed).fit(X, y, Xv, yv)
    m, cl = fit(kind, models(seed, None)[kind], X, y, Xv, yv); return Wrap(m, cl)


def dec(P, dz, tau, K, g):
    c, q = g; p = P.argmax(1); rej = P.max(1) < c
    if q is not None: rej |= dz > tau[q]
    return np.where(rej, -1, p), rej


def prep(kind, X, y, Xv, yv, Z, K, seed):
    e = train(kind, X, y, Xv, yv, seed); nn = NearestNeighbors(n_neighbors=5).fit(X)
    dv = nn.kneighbors(Xv, 5)[0][:, -1]; tau = {q: np.percentile(dv, q) for q in (90, 95, 99)}
    return e.proba(Z, K), nn.kneighbors(Z, 5)[0][:, -1], tau


def job(ds, seed):
    out = f"{R}/zeroabl_{ds}_{seed}.json"
    if os.path.exists(out): return
    t0 = time.time(); d = load(ds); K = len(d["classes"])
    held = [d["classes"].index(c) for c in ZERO[ds]]; known = [c for c in range(K) if c not in held]
    mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known)
    X, y, Xv, yv = d["Xtr"][mtr], d["ytr"][mtr], d["Xva"][mva], d["yva"][mva]
    cnt = np.bincount(y, minlength=K); pss = sorted([c for c in known if c != 0 and cnt[c] > 0], key=lambda c: cnt[c])[:2]
    yt = d["yte"]; unseen = np.isin(yt, held); res = {"ds": ds, "seed": seed, "runs": {}}
    for kind in ["boost", "xgboost", "lightgbm"]:
        sc = {g: [] for g in GRID}
        for ps in pss:   # same multi-pseudo-zero-day selection as v3
            k2 = [c for c in known if c != ps]; m2, mv2 = np.isin(y, k2), np.isin(yv, k2)
            P, dz, tau = prep(kind, X[m2], y[m2], Xv[mv2], yv[mv2], Xv, K, seed)
            for g in GRID: sc[g].append(scores(*dec(P, dz, tau, K, g), yv, yv == ps, k2)["f1_open"])
        g = max(GRID, key=lambda g: np.mean(sc[g]))
        P, dz, tau = prep(kind, X, y, Xv, yv, d["Xte"], K, seed)
        res["runs"][kind + "+tuned"] = dict(scores(*dec(P, dz, tau, K, g), yt, unseen, known), rule=str(g))
    res["minutes"] = (time.time() - t0) / 60; json.dump(res, open(out, "w"))
    print(f"[abl {ds} {seed}] " + " ".join(f"{k} {v['f1_unseen']:.1f}/{v['f1_open']:.1f}" for k, v in res["runs"].items()), flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["edge", "iot23", "unsw", "ton"]):
        for s in [int(x) for x in os.environ.get("SEEDS", "42,123,456,789,1024").split(",")]: job(ds, s)
