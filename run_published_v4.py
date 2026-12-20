"""Published protocols with the final service-aware pipeline (text encoding fitted on training rows, recurring destination
ports, no addresses/source ports/TCP options).  ton: Shaikhanova et al. (full file, duplicates kept, stratified 80/20,
random_state=42).  edge: Alzighaibi et al. (de-duplicated, 15 classes; stratified 80/20, random_state=42).
10% of the 80% is held out as validation for early stopping and the validated layers."""
import json, os, sys, time, warnings, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
from prep import D, TON_CAT, TON_TEXT, EDGE_TEXT, EDGE_PORT, EDGE_DROP, EDGE_CAT, service_port, text_features, leakage_screen
from v3lib import BaggedBoost, oof_proba, logit_adjust_tau, adjust
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
import xgboost as xgb, lightgbm as lgb
ds, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 42
if ds == "ton":
    df = pd.read_csv(f"{D}/ton/TON_IoT_Train_Test_Network.csv", low_memory=False, dtype=str).drop(columns=["src_ip", "dst_ip", "src_port", "label"])
    lab = "type"; text = df[TON_TEXT]; F = df.drop(columns=TON_TEXT + [lab]); F["dst_port"] = service_port(F["dst_port"])
    for c in F.columns:
        if c == "dst_port": continue
        F[c] = F[c].astype("category").cat.codes if c in TON_CAT else pd.to_numeric(F[c].replace("-", "0"), errors="coerce").fillna(0)
else:
    df = pd.read_csv(f"{D}/edge/ML-EdgeIIoT-dataset.csv.gz", low_memory=False, dtype=str)
    for c in df.columns:
        if c != "Attack_type": df[c] = df[c].str.strip().replace({"0": "0.0"})
    df = df.drop_duplicates().reset_index(drop=True); lab = "Attack_type"
    for c in EDGE_PORT: df[c] = service_port(df[c])
    df = df.drop(columns=[c for c in EDGE_DROP if c not in EDGE_TEXT + EDGE_PORT]); text = df[EDGE_TEXT]; F = df.drop(columns=EDGE_TEXT + [lab])
    for c in F.columns: F[c] = F[c].astype("category").cat.codes if c in EDGE_CAT else pd.to_numeric(F[c], errors="coerce").fillna(0)
y = pd.Categorical(df[lab]); classes = list(y.categories); K = len(classes); y = y.codes.astype(int)
itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
ifit, iva = train_test_split(itr, test_size=0.1, stratify=y[itr], random_state=seed)
T = text_features(text.reset_index(drop=True), ifit)
benign = "normal" if ds == "ton" else "Normal"
leak = leakage_screen(pd.concat([F.reset_index(drop=True), T], axis=1).iloc[ifit], np.array(classes)[y[ifit]], benign)
X = pd.concat([F.reset_index(drop=True), T], axis=1).drop(columns=[c for c, _ in leak]).to_numpy(np.float32)
Xf, yf, Xv, yv, Xt, yt = X[ifit], y[ifit], X[iva], y[iva], X[ite], y[ite]
mf = lambda a, b: 100 * f1_score(a, b, average="macro", labels=list(range(K)), zero_division=0)
res = {"ds": ds, "seed": seed, "n": int(len(y)), "d": int(X.shape[1]), "leak": leak}; t = time.time()
m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9, subsample_freq=1, colsample_bytree=0.9, n_jobs=2, random_state=seed, verbose=-1)
m.fit(Xf, yf, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)]); pr = m.predict(Xt); res["lightgbm"] = dict(f1=mf(yt, pr), acc=100 * accuracy_score(yt, pr))
m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=seed, early_stopping_rounds=30, eval_metric="mlogloss")
m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False); pr = m.predict(Xt); res["xgboost"] = dict(f1=mf(yt, pr), acc=100 * accuracy_score(yt, pr))
e = BaggedBoost(seed).fit(Xf, yf, Xv, yv); Pv, Pt = e.proba(Xv, K), e.proba(Xt, K); prior = np.bincount(yf, minlength=K) / len(yf)
tau, _ = logit_adjust_tau(oof_proba(Xf, yf, K, seed), yf, prior, K); use = tau > 0 and mf(yv, adjust(Pv, prior, tau)) > mf(yv, Pv.argmax(1))
pr = adjust(Pt, prior, tau) if use else Pt.argmax(1); res["v3"] = dict(f1=mf(yt, pr), acc=100 * accuracy_score(yt, pr), tau=float(tau), la_used=bool(use))
res["minutes"] = (time.time() - t) / 60; os.makedirs("./v4/published", exist_ok=True)
json.dump(res, open(f"./v4/published/{ds}_{seed}.json", "w")); print(f"[published {ds} {seed}] " + json.dumps({k: res[k] for k in ("lightgbm", "xgboost", "v3")}), flush=True)
