"""Imbalance-handling methods on the final (v4) pipeline, each feeding the same XGBoost detector as the baseline.
Methods: none, ROS, SMOTE, ADASYN, class weighting, CGAN, conditional VAE, WGAN-GP, LW-PGWGAN generator (fixed ratio,
no validation test). Oversampling targets: every attack class smaller than the majority, alpha = 1 (doubling, capped).
Writes $IMBDIR/{ds}_{seed}.json; skips existing files.
Usage: CACHE=cache_v4 python run_imb_v4.py [datasets...]"""
import json, os, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from run import load, targets, classical, augment
from models import GAN, CVAE
from metrics import detection
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

R = os.environ.get("IMBDIR", "./v4/primary/imb"); os.makedirs(R, exist_ok=True)
EPOCHS, ITERS = run.EPOCHS, run.ITERS


def xgbfit(X, y, d, seed, K, w=None):
    t = time.time()
    m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9,
                          tree_method="hist", n_jobs=2, random_state=seed, early_stopping_rounds=30, eval_metric="mlogloss")
    m.fit(X, y, sample_weight=w, eval_set=[(d["Xva"], d["yva"])], verbose=False)
    r = detection(d["yte"], m.predict(d["Xte"]), train_y=d["ytr"], K=K)
    r = {a: b for a, b in r.items() if a != "cm"}
    r["fit_s"] = time.time() - t; r["n_train"] = int(len(y))
    return r


def pools_from(g, aug, need):
    out = {}
    for c in aug:
        P = g.sample(max(2 * need[c], 50), c); out[c] = P[np.isfinite(P).all(1)]
    return out


for ds in (sys.argv[1:] or ["iot23", "unsw", "ton", "edge"]):
    for seed in [int(x) for x in os.environ.get("SEEDS", "42,123,456,789,1024").split(",")]:
        out = f"{R}/{ds}_{seed}.json"
        if os.path.exists(out): continue
        d = load(ds); X, y = d["Xtr"].astype(np.float32), d["ytr"]; K = len(d["classes"])
        aug, need = targets(y, d["classes"]); need1 = need[1.0]
        res = {"ds": ds, "seed": seed, "aug": aug, "need": {str(c): n for c, n in need1.items()}, "runs": {}, "gen_s": {}}
        res["runs"]["none"] = xgbfit(X, y, d, seed, K)
        for m in ["ros", "smote", "adasyn"]:
            try:
                Xa, ya, _ = classical(m, X, y, need1, seed); res["runs"][m] = xgbfit(Xa, ya, d, seed, K)
            except Exception as ex:
                res["runs"][m] = {"error": str(ex)}
        res["runs"]["cw"] = xgbfit(X, y, d, seed, K, w=compute_sample_weight("balanced", y))
        for kd in ["cgan", "cvae", "wgangp", "lw"]:
            t = time.time()
            g = CVAE(X.shape[1], K, seed, steps=EPOCHS * ITERS * 3).fit(X, y) if kd == "cvae" else \
                GAN(kd, X.shape[1], K, seed, epochs=EPOCHS, iters=ITERS).fit(X, y)
            res["gen_s"][kd] = time.time() - t
            Xa, ya = augment(X, y, pools_from(g, aug, need1), need1)
            res["runs"][kd] = xgbfit(Xa, ya, d, seed, K)
            print(f"[imb {ds} {seed}] {kd} {res['runs'][kd]['f1']:.2f} gen {res['gen_s'][kd]:.0f}s", flush=True)
        json.dump(res, open(out, "w"))
        print(f"[imb {ds} {seed}] " + " ".join(f"{k}={v.get('f1', float('nan')):.2f}" for k, v in res["runs"].items()), flush=True)
