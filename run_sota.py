"""State-of-the-art tabular IDS detectors under the same protocol: XGBoost and LightGBM, no augmentation.
Closed world (detection metrics) and zero day (max-probability rejection at 0.6)."""
import json, os, sys, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from metrics import detection
from sklearn.metrics import f1_score
import xgboost as xgb, lightgbm as lgb
R = os.environ.get("SOTADIR", "./results_sota"); os.makedirs(R, exist_ok=True)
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
for ds in (sys.argv[1:] or ["iot23", "unsw", "ton", "edge"]):
    for seed in [int(x) for x in os.environ.get("SEEDS", "42,123,456,789,1024").split(",")]:
        out = f"{R}/{ds}_{seed}.json"
        if os.path.exists(out): continue
        d = run.load(ds); K = len(d["classes"]); res = {"main": {}, "zero": {}}
        for name, m in models(seed, K).items():
            m, cl = fit(name, m, d["Xtr"], d["ytr"], d["Xva"], d["yva"])
            res["main"][name] = detection(d["yte"], cl[m.predict(d["Xte"])], train_y=d["ytr"], K=K)
        held = [d["classes"].index(c) for c in run.ZERO[ds]]; known = [c for c in range(K) if c not in held]
        mtr, mva = np.isin(d["ytr"], known), np.isin(d["yva"], known); yte = d["yte"]; unseen = np.isin(yte, held)
        for name, m in models(seed, K).items():
            m, cl = fit(name, m, d["Xtr"][mtr], d["ytr"][mtr], d["Xva"][mva], d["yva"][mva])
            P = m.predict_proba(d["Xte"]); p = cl[P.argmax(1)]; pu = np.where(P.max(1) < 0.6, -1, p)
            res["zero"][name] = dict(f1_unseen=100 * f1_score(unseen, pu == -1, zero_division=0),
                                     f1_seen=100 * f1_score(yte[~unseen], pu[~unseen], labels=known, average="macro", zero_division=0),
                                     f1_open=100 * f1_score(np.where(unseen, -1, yte), pu, labels=known + [-1], average="macro", zero_division=0))
        for k in ["main", "zero"]:
            for n in res[k]: res[k][n] = {a: b for a, b in res[k][n].items() if a not in ("cm",)}
        json.dump(res, open(out, "w"))
        print(f"[sota {ds} {seed}] xgb {res['main']['xgboost']['f1']:.2f} lgbm {res['main']['lightgbm']['f1']:.2f} "
              f"zero xgb {res['zero']['xgboost']['f1_unseen']:.1f} lgbm {res['zero']['lightgbm']['f1_unseen']:.1f}", flush=True)
