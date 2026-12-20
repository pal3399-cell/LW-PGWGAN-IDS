"""Experiment runner for the reproduction. Each job writes results/<job>.json and is skipped if present.

  python run.py main  <dataset> <seed>   generators + IDS ensembles (closed world)
  python run.py zero  <dataset> <seed>   zero-day open-world protocol
  python run.py cross <seed>             IoT-23 <-> UNSW-NB15 binary transfer
"""
import json, os, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
from models import GAN, CVAE, Ensemble
from metrics import detection, mmd2, fid, ARS

C = os.environ.get("CACHE", "./cache"); R = os.environ.get("RESDIR", "./results")
os.makedirs(R, exist_ok=True)
EPOCHS, ITERS = int(os.environ.get("EPOCHS", 100)), 10
ALPHAS = [0.25, 0.5, 1.0, 2.0]
GATED = {"lw", "noprog", "nogp", "nofm", "nocond"}
ZERO = {"iot23": ["Attack", "Okiru"], "unsw": ["Worms", "Shellcode"],
        "veremi": ["EventualStop", "RandomOffset"], "ton": ["mitm", "ransomware"],
        "edge": ["MITM", "Fingerprinting"]}
ABL = ["noprog", "nogp", "nofm", "nocond", "vanilla"]   # ablations: IoT-23 only


def load(ds):
    d = dict(np.load(f"{C}/{ds}.npz", allow_pickle=False))
    d["classes"] = [str(c) for c in d["classes"]]
    return d


def targets(y, classes, benign=0):
    """Attack classes smaller than the majority class, with the per-alpha synthetic counts."""
    cnt = np.bincount(y, minlength=len(classes)); nmax = cnt.max()
    aug = [c for c in range(len(classes)) if c != benign and 0 < cnt[c] < nmax]
    need = {a: {c: int(min(round(a * cnt[c]), nmax - cnt[c])) for c in aug} for a in ALPHAS}
    return aug, need


def build_pool(kind, gen, ars, aug, need2, X, y, seed):
    """Synthetic pool per class, ordered for selection (gated: ARS >= 0.8 first)."""
    rng = np.random.default_rng(seed)
    pools, raw_ars = {}, {}
    if kind in ("nocond", "vanilla"):
        tot = int(sum(need2[c] for c in aug) * 3) + 2000
        S = gen.sample_uncond(tot)
        lab = ars.rf.predict(S)
        for c in aug:
            pools[c] = S[lab == c]
    else:
        for c in aug:
            pools[c] = gen.sample(max(2 * need2[c], 50), c)
    out = {}
    for c in aug:
        P = pools[c]
        P = P[np.isfinite(P).all(1)]   # drop non-finite samples (counted in raw_ars as missing)
        if len(P) == 0:
            out[c] = P; raw_ars[c] = np.array([]); continue
        s = ars.score(P, c); raw_ars[c] = s
        order = rng.permutation(len(P))
        if kind in GATED:
            passed = order[s[order] >= 0.8]
            rest = order[s[order] < 0.8]
            rest = rest[np.argsort(-s[rest], kind="stable")]
            order = np.concatenate([passed, rest])
        out[c] = P[order]
    return out, raw_ars


def augment(X, y, pools, need):
    Xs, ys = [X], [y]
    for c, n in need.items():
        P = pools.get(c, np.zeros((0, X.shape[1])))
        n = min(n, len(P))
        if n: Xs.append(P[:n]); ys.append(np.full(n, c))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


def classical(method, X, y, need, seed):
    if method == "ros":
        rng = np.random.default_rng(seed); Xs, ys = [X], [y]
        for c, n in need.items():
            i = rng.choice(np.where(y == c)[0], n, replace=True); Xs.append(X[i]); ys.append(y[i])
        return np.vstack(Xs), np.concatenate(ys), None
    from imblearn.over_sampling import SMOTE, ADASYN
    cnt = np.bincount(y)
    strat = {c: int(cnt[c] + n) for c, n in need.items() if n > 0}
    k = 5
    s = SMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k) if method == "smote" else \
        ADASYN(sampling_strategy=strat, random_state=seed, n_neighbors=k)
    Xr, yr = s.fit_resample(X, y)
    syn = (Xr[len(X):], yr[len(X):])
    return Xr.astype(np.float32), yr, syn


def quality(Xs_by_c, X, y, aug, lw, ars):
    """MMD^2 (mean over classes), FID in the LW critic embedding, ARS mean and pass rate."""
    m, ers, egs, yr, yg, sc = [], [], [], [], [], []
    for c in aug:
        S = Xs_by_c.get(c)
        if S is None or len(S) < 5: continue
        Rc = X[y == c]
        m.append(mmd2(Rc, S))
        rr = np.random.default_rng(0)
        ers.append(Rc[rr.choice(len(Rc), min(1000, len(Rc)), replace=False)]); yr += [c] * len(ers[-1])
        egs.append(S[:1000]); yg += [c] * len(egs[-1])
        sc.append(ars.score(S[:1000], c))
    Er = lw.embed(np.vstack(ers), np.array(yr)); Eg = lw.embed(np.vstack(egs), np.array(yg))
    s = np.concatenate(sc)
    return dict(mmd=float(np.mean(m)), fid=fid(Er, Eg), ars_mean=float(s.mean()),
                ars_pass=100 * float((s >= 0.8).mean()))


def fit_eval(Xtr, ytr, d, seed, K, cw=None, train_y=None):
    t = time.time()
    e = Ensemble(seed, cw).fit(Xtr, ytr, d["Xva"], d["yva"], K)
    p = e.predict(d["Xte"])
    r = detection(d["yte"], p, train_y=d["ytr"] if train_y is None else train_y, K=K)
    r["fit_s"] = time.time() - t; r["n_train"] = int(len(ytr))
    return r, e


REUSE = os.environ.get("REUSE")   # directory with earlier results whose ARS-independent runs are reused


def _reuse(kind, ds, seed):
    if not REUSE: return {}
    f = f"{REUSE}/{kind}_{ds}_{seed}.json"
    return json.load(open(f))["runs"] if os.path.exists(f) else {}


def job_main(ds, seed):
    out = f"{R}/main_{ds}_{seed}.json"
    if os.path.exists(out): return
    old = _reuse("main", ds, seed)
    def fe(key, *a, **k):
        # runs that do not use the ARS gate are reused verbatim when available
        if key in old and not key.startswith("lw@") and key not in GATED:
            return old[key], None
        return fit_eval(*a, **k)
    d = load(ds); X, y = d["Xtr"], d["ytr"]; K = len(d["classes"])
    aug, need = targets(y, d["classes"])
    ars = ARS(d, X, y, seed)
    res = {"ds": ds, "seed": seed, "aug": aug, "need": {str(a): {str(c): n for c, n in v.items()} for a, v in need.items()},
           "classes": d["classes"], "runs": {}, "quality": {}, "gen": {}}
    kinds = ["lw", "wgangp", "noprog", "nogp", "nofm", "nocond", "cgan", "vanilla", "cvae"] if ds == "iot23" \
        else ["lw", "wgangp", "cgan", "cvae"]
    gens = {}
    for kd in kinds:
        t = time.time()
        if kd == "cvae":
            g = CVAE(X.shape[1], K, seed, steps=EPOCHS * ITERS * 3).fit(X, y)
        else:
            g = GAN(kd, X.shape[1], K, seed, epochs=EPOCHS, iters=ITERS)
            g.fit(X, y, classes_to_model=aug) if kd in ("nocond", "vanilla") else g.fit(X, y)
        pools, raw = build_pool(kd, g, ars, aug, need[2.0], X, y, seed)
        gens[kd] = (g, pools)
        res["gen"][kd] = dict(train_s=time.time() - t, stabilized=bool(getattr(g, "diverged_first", False)), log=getattr(g, "log", []),
                              raw_ars_pass={str(c): 100 * float((raw[c] >= 0.8).mean()) if len(raw[c]) else None for c in aug},
                              pool={str(c): int(len(pools[c])) for c in aug})
        print(f"[{ds} {seed}] gen {kd} {time.time()-t:.0f}s", flush=True)
    lw = gens["lw"][0]
    for kd, (g, pools) in gens.items():
        sel = {c: pools[c][:need[1.0][c]] for c in aug}
        res["quality"][kd] = quality(sel, X, y, aug, lw, ars)
    # IDS runs
    res["runs"]["noaug"], _ = fe("noaug", X, y, d, seed, K)
    for a in ALPHAS if ds == "iot23" else [1.0]:
        Xa, ya = augment(X, y, gens["lw"][1], need[a])
        res["runs"][f"lw@{a}"], ens = fe(f"lw@{a}", Xa, ya, d, seed, K)
    if True:
        for kd in kinds[1:]:
            Xa, ya = augment(X, y, gens[kd][1], need[1.0])
            res["runs"][kd], _ = fe(kd, Xa, ya, d, seed, K)
        for m in ["ros", "smote", "adasyn"]:
            try:
                Xa, ya, syn = classical(m, X, y, need[1.0], seed)
                res["runs"][m], _ = fe(m, Xa, ya, d, seed, K)
                if syn is not None:
                    res["quality"][m] = quality({c: syn[0][syn[1] == c] for c in aug}, X, y, aug, lw, ars)
            except Exception as ex:
                res["runs"][m] = {"error": str(ex)}
        res["runs"]["cw"], _ = fe("cw", X, y, d, seed, K, cw="balanced")
        if seed == 42 and ds == "iot23":
            sel = {str(c): gens["lw"][1][c][:need[1.0][c]] for c in aug}
            np.savez_compressed(f"{R}/samples_iot23_42.npz", **sel)
    json.dump(res, open(out, "w"))
    print(f"[{ds} {seed}] done", flush=True)


def job_zero(ds, seed):
    out = f"{R}/zero_{ds}_{seed}.json"
    if os.path.exists(out): return
    d = load(ds); K = len(d["classes"])
    held = [d["classes"].index(c) for c in ZERO[ds]]
    known = [c for c in range(K) if c not in held]
    mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known)
    X, y = d["Xtr"][mtr], d["ytr"][mtr]
    dd = dict(d); dd["Xva"], dd["yva"] = d["Xva"][mva], d["yva"][mva]
    aug, need = targets(y, d["classes"])
    ars = ARS(d, X, y, seed)
    g = GAN("lw", X.shape[1], K, seed, epochs=EPOCHS, iters=ITERS).fit(X, y)
    pools, _ = build_pool("lw", g, ars, aug, need[2.0], X, y, seed)
    res = {"ds": ds, "seed": seed, "held": ZERO[ds], "runs": {}}
    yte = d["yte"]; unseen = np.isin(yte, held)
    from sklearn.metrics import f1_score
    oldz = _reuse("zero", ds, seed)
    for name, (Xa, ya) in {"noaug": (X, y), "lw": augment(X, y, pools, need[1.0])}.items():
        if name == "noaug" and "noaug" in oldz:
            res["runs"][name] = oldz["noaug"]; continue
        e = Ensemble(seed).fit(Xa, ya, dd["Xva"], dd["yva"], K)
        P = e.proba(d["Xte"]); p = P.argmax(1); p_open = np.where(P.max(1) < 0.6, -1, p)
        f1_unseen = 100 * f1_score(unseen, p_open == -1, zero_division=0)
        seen = ~unseen
        f1_seen = 100 * f1_score(yte[seen], p_open[seen], labels=known, average="macro", zero_division=0)
        y_open = np.where(unseen, -1, yte)
        f1_open_all = 100 * f1_score(y_open, p_open, labels=known + [-1], average="macro", zero_division=0)
        r = dict(f1_unseen=f1_unseen, f1_seen=f1_seen, f1_open=f1_open_all,
                 unseen_rejected=100 * float((p_open[unseen] == -1).mean()),
                 seen_rejected=100 * float((p_open[seen] == -1).mean()))
        if seed == 42:
            from sklearn.metrics import confusion_matrix
            r["cm_open"] = confusion_matrix(y_open, p_open, labels=list(range(K)) + [-1]).tolist()
        res["runs"][name] = r
    json.dump(res, open(out, "w"))
    print(f"[zero {ds} {seed}] done {res['runs']['lw']['f1_unseen']:.1f}", flush=True)


def job_cross(seed):
    out = f"{R}/cross_{seed}.json"
    if os.path.exists(out): return
    names = ["iot23", "unsw", "ton"]
    D = {n: dict(np.load(f"{C}/cross_{n}.npz")) for n in names}
    def tr(Xr): Z = Xr.copy(); Z[:, :5] = np.log1p(np.maximum(Z[:, :5], 0)); return Z
    res = {"seed": seed, "acc": {}, "mmd": {}}
    for a in names:
        A = D[a]; Za = tr(A["X"]); mu, sd = Za[A["itr"]].mean(0), Za[A["itr"]].std(0) + 1e-9
        S = lambda Z: ((Z - mu) / sd).astype(np.float32)
        Xtr, ytr = S(Za[A["itr"]]), A["y"][A["itr"]]
        Xva, yva = S(Za[A["iva"]]), A["y"][A["iva"]]
        cnt = np.bincount(ytr); mino = int(cnt.argmin())
        g = GAN("lw", 7, 2, seed, epochs=EPOCHS, iters=ITERS).fit(Xtr, ytr)
        n = int(min(cnt[mino], cnt.max() - cnt[mino]))
        Xa = np.vstack([Xtr, g.sample(n, mino)]); ya = np.concatenate([ytr, np.full(n, mino)])
        for name, (XX, yy) in {"noaug": (Xtr, ytr), "lw": (Xa, ya)}.items():
            e = Ensemble(seed).fit(XX, yy, Xva, yva, 2)
            for b in names:
                B = D[b]; Xt = S(tr(B["X"])[B["ite"]]); yt = B["y"][B["ite"]]
                res["acc"][f"{name}|{a}|{b}"] = 100 * float((e.predict(Xt) == yt).mean())
    # benign-traffic domain shift in a pooled standardized space
    Zs = {n: tr(D[n]["X"])[D[n]["itr"]] for n in names}
    pool = np.vstack(list(Zs.values())); mu, sd = pool.mean(0), pool.std(0) + 1e-9
    for a in names:
        for b in names:
            if a != b:
                Ba = ((Zs[a] - mu) / sd)[D[a]["y"][D[a]["itr"]] == 0]
                Bb = ((Zs[b] - mu) / sd)[D[b]["y"][D[b]["itr"]] == 0]
                res["mmd"][f"{a}|{b}"] = mmd2(Ba, Bb, n=2000, seed=seed)
    json.dump(res, open(out, "w"))
    print(f"[cross {seed}] done", res["acc"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "main": job_main(sys.argv[2], int(sys.argv[3]))
    elif cmd == "zero": job_zero(sys.argv[2], int(sys.argv[3]))
    elif cmd == "cross": job_cross(int(sys.argv[2]))
    elif cmd == "all":
        SEEDS = [42, 123, 456, 789, 1024]
        for s in SEEDS: job_main("iot23", s)
        for ds in ["unsw", "ton", "edge"]:
            for s in SEEDS: job_main(ds, s)
        for ds in ["iot23", "unsw", "ton", "edge"]:
            for s in SEEDS: job_zero(ds, s)
        for s in SEEDS: job_cross(s)
