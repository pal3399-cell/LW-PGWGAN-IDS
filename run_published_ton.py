"""Replication of the protocol of Shaikhanova et al. (Sensors 2025, 25(24):7519) on ToN-IoT:
full train_test_network file (211,043 flows), no de-duplication, high-cardinality text columns removed,
stratified 80/20 split with random_state=42. A stratified 10% of the 80% training part is held out as
validation for early stopping, blend weights and the logit-adjustment test (identically for every detector).
v3 is run without the GAN augmentation step, which was never accepted on ToN-IoT under our protocol."""
import json, os, sys, time, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
from prep import D, TON_ID, TON_CAT, onehot
from v3lib import BaggedBoost, oof_proba, logit_adjust_tau, adjust
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import xgboost as xgb, lightgbm as lgb
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
out = f"./results_v31/published_ton_{seed}.json"
df = pd.read_csv(f"{D}/ton/TON_IoT_Train_Test_Network.csv", low_memory=False, dtype=str).drop(columns=TON_ID)
y = pd.Categorical(df["type"]); classes = list(y.categories); y = y.codes.astype(int); K = len(classes)
F = df.drop(columns=["type"])
for c in [c for c in F.columns if c not in TON_CAT]: F[c] = pd.to_numeric(F[c].replace("-", "0"), errors="coerce").fillna(0.0)
for c in TON_CAT: F = onehot(F, c, 8)
X = F.to_numpy(np.float32); print("rows", len(X), "features", X.shape[1], flush=True)
itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
ifit, iva = train_test_split(itr, test_size=0.1, stratify=y[itr], random_state=seed)
Xf, yf, Xv, yv, Xt, yt = X[ifit], y[ifit], X[iva], y[iva], X[ite], y[ite]
mf = lambda a, b: 100 * f1_score(a, b, average="macro", labels=list(range(K)), zero_division=0)
res = {"n": int(len(X)), "classes": classes, "seed": seed}; t = time.time()
m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9, subsample_freq=1, colsample_bytree=0.9, n_jobs=2, random_state=seed, verbose=-1)
m.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)]); p = m.predict(Xt)
res["lightgbm"] = dict(f1=mf(yt, p), acc=100 * accuracy_score(yt, p)); print("lgbm", res["lightgbm"], flush=True)
m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=seed, early_stopping_rounds=30, eval_metric="mlogloss")
m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False); p = m.predict(Xt)
res["xgboost"] = dict(f1=mf(yt, p), acc=100 * accuracy_score(yt, p)); print("xgb", res["xgboost"], flush=True)
e = BaggedBoost(seed).fit(Xf, yf, Xv, yv); Pv, Pt = e.proba(Xv, K), e.proba(Xt, K)
prior = np.bincount(yf, minlength=K) / len(yf)
tau, g = logit_adjust_tau(oof_proba(Xf, yf, K, seed), yf, prior, K)
use = tau > 0 and mf(yv, adjust(Pv, prior, tau)) - mf(yv, Pv.argmax(1)) > 0
p = adjust(Pt, prior, tau) if use else Pt.argmax(1)
res["v3"] = dict(f1=mf(yt, p), acc=100 * accuracy_score(yt, p), tau=float(tau), la_used=bool(use))
res["minutes"] = (time.time() - t) / 60; json.dump(res, open(out, "w")); print("v3", res["v3"], f"{res['minutes']:.1f}min", flush=True)
