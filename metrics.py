"""Evaluation metrics for the reproduction: detection metrics, MMD, tabular FID, ARS."""
import json
import numpy as np
from scipy import linalg
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix


def detection(y, p, benign=0, rare_frac=0.05, train_y=None, K=None):
    K = K or int(max(y.max(), p.max()) + 1)
    labels = list(range(K))
    f1c = f1_score(y, p, labels=labels, average=None, zero_division=0)
    ty = train_y if train_y is not None else y
    freq = np.bincount(ty, minlength=K) / len(ty)
    rare = [c for c in labels if c != benign and 0 < freq[c] < rare_frac]
    w = np.array([1 / freq[c] for c in rare]) if rare else None
    eta = float((w * f1c[rare]).sum() / w.sum()) if rare else float("nan")
    present = [c for c in labels if (y == c).any()]
    f = f1c[present]
    gini = float(np.abs(f[:, None] - f[None, :]).sum() / (2 * len(f) ** 2 * f.mean())) if f.mean() > 0 else float("nan")
    isb = y == benign
    cm = confusion_matrix(y, p, labels=labels)
    far_c = []; miss_c = []
    for c in labels:
        pos, pr = y == c, p == c
        far_c.append(float(np.sum(pr & ~pos) / max(np.sum(~pos), 1)))
        miss_c.append(float(np.sum(~pr & pos) / max(np.sum(pos), 1)))
    return dict(acc=100 * accuracy_score(y, p),
                prec=100 * precision_score(y, p, average="macro", zero_division=0),
                rec=100 * recall_score(y, p, average="macro", zero_division=0),
                f1=100 * f1_score(y, p, average="macro", zero_division=0),
                far=100 * float(np.sum(isb & (p != benign)) / max(isb.sum(), 1)),
                eta=eta, gini=gini, f1c=f1c.tolist(), far_c=far_c, miss_c=miss_c,
                cm=cm.tolist(), rare=rare)


def mmd2(X, Y, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(n, len(Y)), replace=False)]
    Z = np.vstack([X, Y]).astype(np.float64)
    sq = (Z ** 2).sum(1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
    s2 = np.median(D2[np.triu_indices_from(D2, 1)])
    K = np.exp(-D2 / (s2 if s2 > 0 else 1.0))
    a = len(X)
    return float(K[:a, :a].mean() + K[a:, a:].mean() - 2 * K[:a, a:].mean())


def fid(Er, Eg):
    mu1, mu2 = Er.mean(0), Eg.mean(0)
    s1, s2 = np.cov(Er, rowvar=False), np.cov(Eg, rowvar=False)
    try:
        cs = linalg.sqrtm(s1 @ s2)
        if np.iscomplexobj(cs): cs = cs.real
        tr = np.trace(cs)
    except Exception:
        # equivalent: tr sqrt(s1 s2) = tr sqrt(s1^1/2 s2 s1^1/2), computed with symmetric eigensolvers
        w, V = np.linalg.eigh(s1); r1 = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
        tr = np.sqrt(np.clip(np.linalg.eigvalsh(r1 @ s2 @ r1), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2) - 2 * tr)


class ARS:
    """Attack Realism Score, Eq. (9): 0.30 C_proto + 0.25 C_temp + 0.20 C_pay + 0.25 C_sig.

    C_proto : every one-hot protocol/service/state group has at most one active category and its
              pattern occurs in the real training data
              (datasets without categorical groups: all features inside the widened real range)
    C_temp  : timing features non-negative where the real data are, and inside the widened
              real range of the class
    C_pay   : byte/packet (VeReMi: distance/speed) features likewise
    C_sig   : a Random Forest trained on real data assigns the record to its conditioned class
    "widened" = [p0.5, p99.5] of the real class, extended by 10% of its span on each side.
    """
    W = (0.30, 0.25, 0.20, 0.25)

    def __init__(self, meta, Xtr, ytr, seed=0):
        from sklearn.ensemble import RandomForestClassifier
        self.mu, self.sd, self.log = meta["mu"], meta["sd"], meta["logcols"]
        self.groups = json.loads(str(meta["groups"]))
        kinds = meta["kinds"]
        self.temp = np.where(kinds == "temp")[0]; self.pay = np.where(kinds == "pay")[0]
        R = self.raw(Xtr)
        self.nonneg = R.min(0) >= 0
        self.rng = {}
        for c in np.unique(ytr):
            lo, hi = np.percentile(R[ytr == c], [0.5, 99.5], axis=0)
            span = np.maximum(hi - lo, 1e-6)
            self.rng[c] = (lo - 0.1 * span, hi + 0.1 * span)
        lo, hi = np.percentile(R, [0.1, 99.9], axis=0); span = np.maximum(hi - lo, 1e-6)
        self.glob = (lo - 0.1 * span, hi + 0.1 * span)
        # protocol patterns observed in real training data, per one-hot group (a group may be
        # incomplete after the collinearity filter, so "no active category" can be valid)
        self.allowed = [set(map(tuple, (R[:, g] > 0.5).astype(np.int8))) for g in self.groups]
        self.rf = RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=seed).fit(Xtr, ytr)

    def raw(self, Z):
        R = Z * self.sd + self.mu
        R[:, self.log] = np.expm1(np.clip(R[:, self.log], -20, 50))
        return R

    def _inrange(self, R, cols, c):
        if len(cols) == 0: return np.ones(len(R), bool)
        lo, hi = self.rng[c]
        ok = (R[:, cols] >= lo[cols]) & (R[:, cols] <= hi[cols])
        nn = self.nonneg[cols]
        ok &= ~((R[:, cols] < 0) & nn)
        return ok.all(1)

    def score(self, Z, c):
        R = self.raw(Z.astype(np.float64))
        if self.groups:
            cp = np.ones(len(R), bool)
            for g, A in zip(self.groups, self.allowed):
                pat = (R[:, g] > 0.5).astype(np.int8)
                cp &= ((pat.sum(1) <= 1) & np.fromiter((tuple(p) in A for p in pat), bool, len(pat)))
        else:
            cp = ((R >= self.glob[0]) & (R <= self.glob[1])).all(1)
        ct = self._inrange(R, self.temp, c)
        cpay = self._inrange(R, self.pay, c)
        cs = self.rf.predict(Z) == c
        w = self.W
        return w[0] * cp + w[1] * ct + w[2] * cpay + w[3] * cs
