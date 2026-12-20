"""Inference cost of the deployed LW-PGWGAN-IDS detector (seed-bagged boosting ensemble + logit adjustment + kNN distance test)
and of XGBoost / LightGBM, on the primary split, seed 42."""
import json, os, pickle, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from v3lib import BaggedBoost
from sklearn.neighbors import NearestNeighbors
import xgboost as xgb, lightgbm as lgb
out = {}
for ds in ["iot23", "unsw", "ton", "edge"]:
    d = run.load(ds); X, y, Xv, yv, Xt = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["Xte"]; K = len(d["classes"])
    t = time.time(); e = BaggedBoost(42).fit(X, y, Xv, yv); tr = time.time() - t
    nn = NearestNeighbors(n_neighbors=5).fit(X)
    one = Xt[:1]
    for _ in range(3): e.proba(one, K)
    t = time.time(); [e.proba(Xt[i:i+1], K) for i in range(50)]; lat = (time.time() - t) / 50 * 1000
    t = time.time(); [nn.kneighbors(Xt[i:i+1], 5) for i in range(50)]; latn = (time.time() - t) / 50 * 1000
    t = time.time(); e.proba(Xt, K); nn.kneighbors(Xt, 5); thr = len(Xt) / (time.time() - t)
    size = len(pickle.dumps(e)) / 1e6; sizen = len(pickle.dumps(nn)) / 1e6
    r = dict(train_s=tr, latency_ms=lat, knn_latency_ms=latn, throughput=thr, size_mb=size, knn_size_mb=sizen)
    for name, m in {"xgboost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=42, early_stopping_rounds=30, eval_metric="mlogloss"),
                    "lightgbm": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9, subsample_freq=1, colsample_bytree=0.9, n_jobs=2, random_state=42, verbose=-1)}.items():
        t = time.time()
        if name == "xgboost": m.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        else: m.fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)])
        trm = time.time() - t
        for _ in range(3): m.predict_proba(one)
        t = time.time(); [m.predict_proba(Xt[i:i+1]) for i in range(50)]; l = (time.time() - t) / 50 * 1000
        t = time.time(); m.predict_proba(Xt); th = len(Xt) / (time.time() - t)
        r[name] = dict(train_s=trm, latency_ms=l, throughput=th, size_mb=len(pickle.dumps(m)) / 1e6)
    out[ds] = r; print(ds, json.dumps(r), flush=True)
json.dump(out, open("./efficiency_prop.json", "w"), indent=1)
