"""LW-PGWGAN-IDS v3, closed world. Design fixed on validation (seed 42, split halves) before any test use:
boosting ensemble (log-loss weights) + validated per-class GAN augmentation + logit adjustment (accepted on validation)."""
import json, os, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from run import load, targets
from plus import GANPlus
from metrics import detection
from v3lib import BoostEnsemble, BaggedBoost, oof_proba, logit_adjust_tau, adjust, boot_se_gain
from sklearn.metrics import f1_score
R = os.environ.get("RESDIR", "./results_v31"); os.makedirs(R, exist_ok=True)


def job(ds, seed):
    out = f"{R}/main_{ds}_{seed}.json"
    if os.path.exists(out): return
    t0 = time.time(); d = load(ds); X, y = d["Xtr"], d["ytr"]; K = len(d["classes"]); Xv, yv = d["Xva"], d["yva"]
    mf = lambda yt, p: 100 * f1_score(yt, p, average="macro", labels=list(range(K)), zero_division=0)
    e0 = BoostEnsemble(seed).fit(X, y, Xv, yv); best = mf(yv, e0.predict(Xv)); be = e0; pbest = e0.predict(Xv)
    base_test = detection(d["yte"], e0.predict(d["Xte"]), train_y=y, K=K)      # detector alone (ablation)
    aug, need = targets(y, d["classes"])
    g = GANPlus(d, X.shape[1], K, seed, epochs=100, iters=10).fit(X, y, Xv, yv, aug)
    pools = {c: g.filtered_pool(c, need[1.0][c], Xv, yv)[0] for c in aug}
    fv = f1_score(yv, e0.predict(Xv), average=None, labels=list(range(K)), zero_division=0)
    cnt = np.bincount(y, minlength=K); sel = []; Xa, ya = X, y
    for c in sorted(aug, key=lambda c: cnt[c]):
        if fv[c] >= 0.99 or len(pools[c]) == 0: continue
        cand = sel + [c]
        Xc = np.vstack([X] + [pools[k] for k in cand]).astype(np.float32); yc = np.concatenate([y] + [np.full(len(pools[k]), k) for k in cand])
        e = BoostEnsemble(seed).fit(Xc, yc, Xv, yv); pc = e.predict(Xv); v = mf(yv, pc); se = boot_se_gain(yv, pc, pbest, K)
        if v - best > 2 * se: best, be, sel, Xa, ya, pbest = v, e, cand, Xc, yc, pc
    be = BaggedBoost(seed).fit(Xa, ya, Xv, yv)                                 # final detector: seed-bagged
    aug_test = detection(d["yte"], be.predict(d["Xte"]), train_y=y, K=K)
    prior = np.bincount(ya, minlength=K) / len(ya); real = np.arange(len(ya)) < len(y)
    Po = oof_proba(Xa, ya, K, seed); tau, oof_gain = logit_adjust_tau(Po[real], y, prior, K)
    Pv = be.proba(Xv, K); gain_v = mf(yv, adjust(Pv, prior, tau)) - mf(yv, Pv.argmax(1))
    use = tau > 0 and gain_v > 0
    Pt = be.proba(d["Xte"], K); p = adjust(Pt, prior, tau) if use else Pt.argmax(1)
    res = dict(ds=ds, seed=seed, weights=[float(w) for w in be.w], selected=[d["classes"][c] for c in sel], tau=tau, la_used=bool(use),
               la_val_gain=float(gain_v), run=detection(d["yte"], p, train_y=y, K=K), detector_only=base_test, detector_aug=aug_test,
               minutes=(time.time() - t0) / 60)
    json.dump(res, open(out, "w"))
    print(f"[v3.1 {ds} {seed}] f1 {res['run']['f1']:.2f} (det {base_test['f1']:.2f}, +aug {aug_test['f1']:.2f}) sel={res['selected']} tau={tau} used={use} {res['minutes']:.1f}min", flush=True)


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["edge", "iot23", "unsw", "ton"]):
        for s in [int(x) for x in os.environ.get("SEEDS", "42,123,456,789,1024").split(",")]: job(ds, s)
