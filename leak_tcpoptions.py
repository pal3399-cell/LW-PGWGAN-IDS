"""Leakage ablation: Edge-IIoTset with vs without tcp.options (raw TCP option bytes incl. timestamps).
Same sample, same split, same XGBoost. Writes leak_tcpoptions.json."""
import json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import f1_score
D = "./data"
out = {}
for tag, c in [("without", "cache_v4"), ("with", "cache_leak_opts")]:
    z = np.load(f"{c}/edge.npz", allow_pickle=True)
    r = {}
    for s in [42, 123, 456]:
        m = xgb.XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=2, random_state=s)
        m.fit(z["Xtr"], z["ytr"])
        r[s] = {"val": 100*f1_score(z["yva"], m.predict(z["Xva"]), average="macro"),
                "test": 100*f1_score(z["yte"], m.predict(z["Xte"]), average="macro")}
    out[tag] = {"d": int(z["Xtr"].shape[1]), "runs": r,
                "val_mean": float(np.mean([v["val"] for v in r.values()])),
                "test_mean": float(np.mean([v["test"] for v in r.values()]))}
    print(tag, out[tag]["d"], round(out[tag]["val_mean"], 2), round(out[tag]["test_mean"], 2))
# how session-specific is the field?
df = pd.read_csv(f"{D}/edge/ML-EdgeIIoT-dataset.csv.gz", usecols=["tcp.options", "Attack_type"], dtype=str)
s = df["tcp.options"].fillna("0").str.strip()
ne = s[~s.isin(["0", "0.0", ""])]
vc = ne.value_counts()
out["field"] = {"records": int(len(s)), "nonempty": int(len(ne)), "distinct_nonempty": int(len(vc)),
                "singleton_share": float((vc == 1).sum() / len(vc)),
                "classes_per_value_mean": float(df.loc[ne.index].groupby(ne)["Attack_type"].nunique().mean())}
print(out["field"])
json.dump(out, open("leak_tcpoptions.json", "w"), indent=1, default=str)
