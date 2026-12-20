"""Runner for LW-PGWGAN-IDS+ (improved method). Writes results/plus_<regime>_<ds>_<seed>.json.

  python run_plus.py <regime> <dataset> <seed>    regime in {standard, fewshot, zero, dev}
  python run_plus.py all

All selection (augmentation ratio, per-class inclusion, checkpoint, thresholds) uses the
validation split only; the test split is scored once per run.
"""
import json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from models import GAN, CVAE, Ensemble
from metrics import detection, ARS
from plus import GANPlus
from run import load, targets, build_pool, augment, classical, ZERO

R = os.environ.get("RESDIR", "./results")
EPOCHS = int(os.environ.get("EPOCHS", 100)); ITERS_PLUS = 12
ALPHAS = [0.25, 0.5, 1.0, 2.0]
FEW = 50
SEEDS = [42, 123, 456, 789, 1024]


def proxy_f1(Xa, ya, Xv, yv, K, seed):
    """Validation macro-F1 and per-class F1 of the same IDS ensemble that is deployed.
    (A first version used a 100-tree Random Forest as a cheap proxy; it did not benefit from
    augmentation and therefore rejected it everywhere, so the deployed ensemble is used.)"""
    from sklearn.metrics import f1_score
    # validation is also used inside Ensemble for member weighting; selection uses its argmax.
    e = Ensemble(seed).fit(Xa, ya, Xv, yv, K)
    p = e.predict(Xv)
    return f1_score(yv, p, average="macro"), f1_score(yv, p, labels=list(range(K)), average=None, zero_division=0)


def plus_policy(g, ars, X, y, d, aug, need, K, seed):
    """Build filtered + ARS-ordered pools, then choose alpha and per-class inclusion on validation."""
    Xv, yv = d["Xva"], d["yva"]
    pools, kept = {}, {}
    for c in aug:
        P, _ = g.filtered_pool(c, max(need[2.0][c], 1), Xv, yv)
        if len(P):
            s = ars.score(P, c); order = np.argsort(-(s >= 0.8).astype(int), kind="stable")
            P = P[order]
        pools[c] = P; kept[c] = len(P)
    base_f1, base_c = proxy_f1(X, y, Xv, yv, K, seed)
    best = (base_f1, 0.0)
    scores = {}
    for a in ALPHAS:
        Xa, ya = augment(X, y, pools, need[a]); f, _ = proxy_f1(Xa, ya, Xv, yv, K, seed); scores[a] = f
        if f > best[0]: best = (f, a)
    alpha = best[1]
    include = []
    if alpha > 0:
        Xa, ya = augment(X, y, pools, need[alpha]); _, fc = proxy_f1(Xa, ya, Xv, yv, K, seed)
        include = [c for c in aug if fc[c] >= base_c[c]]
    sel = {c: (need[alpha][c] if (alpha > 0 and c in include) else 0) for c in aug}
    info = dict(alpha=alpha, include=include, val_proxy=scores, val_base=base_f1, kept=kept)
    return pools, sel, info


def fewshot_subset(y, aug_all, cap=FEW):
    rng = np.random.default_rng(0); keep = []
    for c in np.unique(y):
        i = np.where(y == c)[0]
        keep.append(rng.choice(i, min(cap, len(i)), replace=False) if c in aug_all else i)
    return np.sort(np.concatenate(keep))


def evaluate(Xa, ya, d, seed, K, train_y, cw=None):
    e = Ensemble(seed, cw).fit(Xa, ya, d["Xva"], d["yva"], K)
    r = detection(d["yte"], e.predict(d["Xte"]), train_y=train_y, K=K); r["n_train"] = int(len(ya))
    return r


def job(regime, ds, seed):
    out = f"{R}/plus_{regime}_{ds}_{seed}.json"
    if os.path.exists(out): return
    t0 = time.time()
    d = load(ds); K = len(d["classes"])
    X, y = d["Xtr"], d["ytr"]
    if regime == "fewshot":
        attacks = [c for c in range(1, K)]
        idx = fewshot_subset(y, attacks); X, y = X[idx], y[idx]
    if regime == "zero":
        return job_zero(ds, seed, d, K, out)
    aug, need = targets(y, d["classes"])
    ars = ARS(d, X, y, seed)
    res = {"regime": regime, "ds": ds, "seed": seed, "runs": {}, "info": {}, "n_train": int(len(y))}
    # improved generator
    g = GANPlus(d, X.shape[1], K, seed, epochs=EPOCHS, iters=ITERS_PLUS).fit(X, y, d["Xva"], d["yva"], aug)
    pools, sel, info = plus_policy(g, ars, X, y, d, aug, need, K, seed)
    info["train_s"] = g.train_time; info["best_val_mmd"] = g.best_val_mmd; info["log"] = g.log
    info["ars_pass_raw"] = {str(c): 100 * float((ars.score(g.sample(500, c), c) >= 0.8).mean()) for c in aug}
    res["info"]["plus"] = info
    Xa, ya = augment(X, y, pools, sel)
    res["runs"]["plus"] = evaluate(Xa, ya, d, seed, K, y)
    print(f"[{regime} {ds} {seed}] plus alpha={info['alpha']} incl={len(info['include'])}/{len(aug)} "
          f"f1={res['runs']['plus']['f1']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    if regime == "dev":
        json.dump(res, open(out, "w")); return
    # baselines
    res["runs"]["noaug"] = evaluate(X, y, d, seed, K, y)
    res["runs"]["cw"] = evaluate(X, y, d, seed, K, y, cw="balanced")
    for m in ["ros", "smote", "adasyn"]:
        try:
            Xa, ya, _ = classical(m, X, y, need[1.0], seed); res["runs"][m] = evaluate(Xa, ya, d, seed, K, y)
        except Exception as ex:
            res["runs"][m] = {"error": str(ex)}
    # SMOTE with alpha chosen on validation by the same procedure (fair counterpart)
    try:
        bestv = (-1, None)
        for a in ALPHAS:
            Xa, ya, _ = classical("smote", X, y, need[a], seed)
            f, _ = proxy_f1(Xa, ya, d["Xva"], d["yva"], K, seed)
            if f > bestv[0]: bestv = (f, a)
        base_f, _ = proxy_f1(X, y, d["Xva"], d["yva"], K, seed)
        if bestv[0] > base_f:
            Xa, ya, _ = classical("smote", X, y, need[bestv[1]], seed)
        else:
            Xa, ya = X, y
        res["runs"]["smote_val"] = evaluate(Xa, ya, d, seed, K, y)
        res["info"]["smote_val_alpha"] = bestv[1] if bestv[0] > base_f else 0.0
    except Exception as ex:
        res["runs"]["smote_val"] = {"error": str(ex)}
    if regime == "fewshot":
        for kd in ["lw", "wgangp", "cgan", "cvae"]:
            gg = CVAE(X.shape[1], K, seed, steps=EPOCHS * 10 * 3).fit(X, y) if kd == "cvae" else \
                GAN(kd, X.shape[1], K, seed, epochs=EPOCHS, iters=10).fit(X, y)
            pl, _ = build_pool(kd, gg, ars, aug, need[2.0], X, y, seed)
            Xa, ya = augment(X, y, pl, need[1.0]); res["runs"][kd] = evaluate(Xa, ya, d, seed, K, y)
    json.dump(res, open(out, "w"))
    print(f"[{regime} {ds} {seed}] done {time.time()-t0:.0f}s " +
          " ".join(f"{k}={v['f1']:.2f}" for k, v in res["runs"].items() if "f1" in v), flush=True)


def job_zero(ds, seed, d, K, out):
    from sklearn.neighbors import NearestNeighbors
    from sklearn.metrics import f1_score
    t0 = time.time()
    held = [d["classes"].index(c) for c in ZERO[ds]]
    known = [c for c in range(K) if c not in held]
    mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known)
    X, y = d["Xtr"][mtr], d["ytr"][mtr]; Xv, yv = d["Xva"][mva], d["yva"][mva]
    dd = dict(d); dd["Xva"], dd["yva"] = Xv, yv
    aug, need = targets(y, d["classes"])
    ars = ARS(d, X, y, seed)
    g = GANPlus(d, X.shape[1], K, seed, epochs=EPOCHS, iters=ITERS_PLUS).fit(X, y, Xv, yv, aug)
    pools, sel, info = plus_policy(g, ars, X, y, dd, aug, need, K, seed)
    # distance-based rejection: 5-NN distance to known training data, threshold = val 99th percentile
    nn = NearestNeighbors(n_neighbors=5).fit(X)
    dist = lambda Z: nn.kneighbors(Z)[0].mean(1)
    thr = np.percentile(dist(Xv), 99)
    yte = d["yte"]; unseen = np.isin(yte, held); seen = ~unseen; dte = dist(d["Xte"])
    UNK = K  # explicit unknown class index for the open-set model
    U = g.unknown_samples(int(0.10 * len(y)), Xv, yv, known)
    info["n_unknown"] = int(len(U))

    def score(P, p_extra_unknown=None, use_dist=False):
        p = P.argmax(1); rej = P.max(1) < 0.6
        if p_extra_unknown is not None: rej |= p_extra_unknown
        if use_dist: rej |= dte > thr
        po = np.where(rej, -1, p)
        r = dict(f1_unseen=100 * f1_score(unseen, po == -1, zero_division=0),
                 f1_seen=100 * f1_score(yte[seen], po[seen], labels=known, average="macro", zero_division=0),
                 unseen_rejected=100 * float((po[unseen] == -1).mean()),
                 seen_rejected=100 * float((po[seen] == -1).mean()))
        if seed == 42:
            from sklearn.metrics import confusion_matrix
            r["cm_open"] = confusion_matrix(np.where(unseen, -1, yte), po, labels=list(range(K)) + [-1]).tolist()
        return r
    res = {"regime": "zero", "ds": ds, "seed": seed, "held": ZERO[ds], "runs": {}, "info": {"plus": {k: v for k, v in info.items() if k != "log"}}}
    e0 = Ensemble(seed).fit(X, y, Xv, yv, K); P0 = e0.proba(d["Xte"])
    res["runs"]["noaug"] = score(P0)
    res["runs"]["noaug+dist"] = score(P0, use_dist=True)
    Xa, ya = augment(X, y, pools, sel)
    if len(U):
        Xa = np.vstack([Xa, U]).astype(np.float32); ya = np.concatenate([ya, np.full(len(U), UNK)])
        Uv = g.unknown_samples(max(50, int(0.10 * len(yv))), Xv, yv, known)
        Xv2 = np.vstack([Xv, Uv]).astype(np.float32); yv2 = np.concatenate([yv, np.full(len(Uv), UNK)])
    else:
        Xv2, yv2 = Xv, yv
    e1 = Ensemble(seed).fit(Xa, ya, Xv2, yv2, K + 1); P1 = e1.proba(d["Xte"])
    res["runs"]["plus"] = score(P1[:, :K], p_extra_unknown=(P1.argmax(1) == UNK), use_dist=True)
    res["runs"]["plus_nodist"] = score(P1[:, :K], p_extra_unknown=(P1.argmax(1) == UNK))
    json.dump(res, open(out, "w"))
    print(f"[zero {ds} {seed}] done {time.time()-t0:.0f}s " +
          " ".join(f"{k}={v['f1_unseen']:.1f}/{v['f1_seen']:.1f}" for k, v in res["runs"].items()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "all":
        for regime in ["fewshot", "standard", "zero"]:
            for ds in ["iot23", "unsw", "veremi"]:
                for s in SEEDS: job(regime, ds, s)
    else:
        job(sys.argv[1], sys.argv[2], int(sys.argv[3]))
