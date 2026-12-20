"""Measure IDS inference cost and model sizes on this CPU (IoT-23, seed 42, no augmentation and LW alpha=1)."""
import sys, os, time, json, pickle, resource, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run
from models import Ensemble, GAN
d = run.load("iot23"); X, y = d["Xtr"], d["ytr"]; K = len(d["classes"]); Xte = d["Xte"]
e = Ensemble(42).fit(X, y, d["Xva"], d["yva"], K)
out = {"cpu": "Intel Xeon @ 2.10 GHz, 2 vCPU", "d": int(X.shape[1]), "K": K}
def lat(f, n=2000):
    idx = np.random.default_rng(0).integers(0, len(Xte), n)
    for i in idx[:50]: f(Xte[i:i+1])
    t = time.perf_counter()
    for i in idx: f(Xte[i:i+1])
    return 1000 * (time.perf_counter() - t) / n
def thr(f):
    t = time.perf_counter(); f(Xte); return len(Xte) / (time.perf_counter() - t)
names = ["rf", "hgb", "mlp"]
for nm, m in zip(names, e.models):
    out[nm] = dict(latency_ms=lat(m.predict_proba), throughput=thr(m.predict_proba),
                   size_mb=len(pickle.dumps(m)) / 2**20)
out["ensemble"] = dict(latency_ms=lat(e.proba, 1000), throughput=thr(e.proba),
                       size_mb=sum(out[n]["size_mb"] for n in names))
mlp = e.models[2]; dims = [X.shape[1], 256, 128, K]
out["mlp_mflops"] = sum(2 * a * b for a, b in zip(dims[:-1], dims[1:])) / 1e6
out["mlp_params"] = int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))
out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
# generator sampling cost
g = GAN("lw", X.shape[1], K, 42, epochs=3, iters=2).fit(X, y)
t = time.perf_counter(); g.sample(10000, 1); out["gen_sample_per_1k_ms"] = (time.perf_counter() - t) * 100
import jax
out["gen_params"] = int(sum(np.size(v) for v in jax.tree_util.tree_leaves(g.G)))  if hasattr(g, "G") else None
json.dump(out, open("./results5/efficiency.json", "w"), indent=1)
print(json.dumps(out, indent=1))
