"""Diagnosis on the final pipeline (validation split only, seed 42, XGBoost as in the baseline).
1) Minority-class macro-F1 when the training records of minority classes (< 10% of the majority) are cut to 100/50/25%.
2) The most frequent confusion on the validation split with all data.
Writes diag_v4.json."""
import json, os, sys, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import run
from sklearn.metrics import f1_score, confusion_matrix
import xgboost as xgb

def fit(X, y, Xv, yv, seed=42):
    m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9,
                          tree_method="hist", n_jobs=2, random_state=seed, early_stopping_rounds=30, eval_metric="mlogloss")
    m.fit(X, y, eval_set=[(Xv, yv)], verbose=False); return m

out = {}
for ds in ["iot23", "unsw", "ton", "edge"]:
    d = run.load(ds); X, y, Xv, yv = d["Xtr"], d["ytr"], d["Xva"], d["yva"]; cl = d["classes"]
    cnt = np.bincount(y); minor = [c for c in range(len(cl)) if cnt[c] < 0.1 * cnt.max()]
    rng = np.random.default_rng(42); r = {}
    for frac in [1.0, 0.5, 0.25]:
        keep = np.ones(len(y), bool)
        for c in minor:
            idx = np.where(y == c)[0]; drop = rng.choice(idx, len(idx) - max(int(round(frac * len(idx))), 5), replace=False)
            keep[drop] = False
        p = fit(X[keep], y[keep], Xv, yv).predict(Xv)
        r[str(frac)] = 100 * f1_score(yv, p, labels=minor, average="macro", zero_division=0)
        if frac == 1.0:
            cm = confusion_matrix(yv, p, labels=range(len(cl))); np.fill_diagonal(cm, 0)
            i, j = np.unravel_index(cm.argmax(), cm.shape)
            conf = {"true": cl[i], "pred": cl[j], "n": int(cm[i, j]), "val_n_true": int((yv == i).sum())}
    out[ds] = {"minor": [cl[c] for c in minor], "minor_train_n": [int(cnt[c]) for c in minor], "f1": r, "confusion": conf}
    print(ds, out[ds], flush=True)
json.dump(out, open("diag_v4.json", "w"), indent=1)
