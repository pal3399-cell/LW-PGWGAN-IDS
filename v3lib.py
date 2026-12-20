"""LW-PGWGAN-IDS v3 building blocks.

BoostEnsemble : LightGBM + XGBoost + HistGB soft vote, weights from validation macro-F1.
oof_bias      : per-class decision biases tuned on 3-fold out-of-fold training predictions.
"""
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


class BoostEnsemble:
    def __init__(self, seed):
        self.seed = seed

    def _models(self):
        s = self.seed
        return [lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.9, subsample_freq=1,
                                   colsample_bytree=0.9, n_jobs=2, random_state=s, verbose=-1),
                xgb.XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.9, colsample_bytree=0.9,
                                  tree_method="hist", n_jobs=2, random_state=s, early_stopping_rounds=30, eval_metric="mlogloss"),
                HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, early_stopping=True, random_state=s)]

    def fit(self, X, y, Xv, yv, weights=True):
        self.classes = np.unique(y); mp = {c: i for i, c in enumerate(self.classes)}
        yy = np.array([mp[c] for c in y]); vm = np.isin(yv, self.classes); yvv = np.array([mp[c] for c in yv[vm]])
        self.models = []
        for i, m in enumerate(self._models()):
            if i == 0: m.fit(X, yy, eval_set=[(Xv[vm], yvv)], callbacks=[lgb.early_stopping(30, verbose=False)])
            elif i == 1: m.fit(X, yy, eval_set=[(Xv[vm], yvv)], verbose=False)
            else: m.fit(X, yy)
            self.models.append(m)
        if weights and vm.sum():
            # weights chosen on validation from a simplex grid (step 0.25), single models included,
            # so the ensemble is never worse than its best member on validation
            Ps = [m.predict_proba(Xv[vm]) for m in self.models]
            grid = [np.array([a, b, 4 - a - b]) / 4 for a in range(5) for b in range(5 - a)]
            from sklearn.metrics import log_loss
            sc = [-log_loss(yvv, np.clip(sum(w * P for w, P in zip(g, Ps)), 1e-9, 1), labels=list(range(len(self.classes)))) for g in grid]
            self.w = grid[int(np.argmax(sc))]                        # blend with the lowest validation log-loss
        else:
            self.w = np.ones(3) / 3
        return self

    def proba_local(self, X):
        return sum(w * m.predict_proba(X) for w, m in zip(self.w, self.models))

    def proba(self, X, K):
        """Probabilities over the global label space 0..K-1 (columns for unseen labels are zero)."""
        P = np.zeros((len(X), K)); P[:, self.classes] = self.proba_local(X); return P

    def predict(self, X):
        return self.classes[self.proba_local(X).argmax(1)]


def _bias_search(L, y, labels, grid, rounds=2):
    b = np.zeros(L.shape[1])
    def f(bb): return f1_score(y, (L + bb).argmax(1), average="macro", labels=labels, zero_division=0)
    best = f(b)
    for _ in range(rounds):
        changed = False
        for c in range(L.shape[1]):
            for g in grid:
                bb = b.copy(); bb[c] = g; v = f(bb)
                if v > best + 1e-9: best, b, changed = v, bb, True
        if not changed: break
    return b


def oof_bias(X, y, real_mask, K, seed, grid=np.arange(-2, 2.01, 0.25)):
    """Tune per-class log-probability biases on 3-fold out-of-fold predictions of the real training records."""
    P = np.zeros((len(y), K))
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        # internal validation for early stopping: a stratified 10% of the training fold
        rng = np.random.default_rng(seed); v = rng.random(len(tr)) < 0.1
        e = BoostEnsemble(seed).fit(X[tr[~v]], y[tr[~v]], X[tr[v]], y[tr[v]], weights=False)
        P[te] = e.proba(X[te], K)
    L = np.log(np.clip(P[real_mask], 1e-9, 1))
    return _bias_search(L, y[real_mask], list(range(K)), grid)


def apply_bias(P, b): return (np.log(np.clip(P, 1e-9, 1)) + b).argmax(1)


def oof_proba(X, y, K, seed):
    """3-fold out-of-fold class probabilities of the boosting ensemble on the training records."""
    P = np.zeros((len(y), K))
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        rng = np.random.default_rng(seed); v = rng.random(len(tr)) < 0.1
        e = BoostEnsemble(seed).fit(X[tr[~v]], y[tr[~v]], X[tr[v]], y[tr[v]], weights=False)
        P[te] = e.proba(X[te], K)
    return P


def logit_adjust_tau(P, y, prior, K, grid=np.arange(0, 1.51, 0.125)):
    """Logit adjustment (Menon et al., ICLR 2021): score_c = log p_c - tau * log prior_c; tau chosen on OOF macro-F1."""
    L = np.log(np.clip(P, 1e-9, 1)); lp = np.log(prior)
    sc = [f1_score(y, (L - t * lp).argmax(1), average="macro", labels=list(range(K)), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(sc))]), float(max(sc) - sc[0])


def adjust(P, prior, tau): return (np.log(np.clip(P, 1e-9, 1)) - tau * np.log(prior)).argmax(1)


class BaggedBoost:
    """Seed-bagged BoostEnsemble: averages the probabilities of `n` ensembles trained with different seeds."""
    def __init__(self, seed, n=3):
        self.seeds = [seed + 1000 * i for i in range(n)]

    def fit(self, X, y, Xv, yv):
        self.members = [BoostEnsemble(s).fit(X, y, Xv, yv) for s in self.seeds]
        self.classes = self.members[0].classes; self.w = np.mean([m.w for m in self.members], 0)
        return self

    def proba(self, X, K): return np.mean([m.proba(X, K) for m in self.members], 0)

    def predict(self, X): return self.proba(X, int(self.classes.max()) + 1).argmax(1)


def boot_se_gain(y, p_new, p_old, K, B=200, seed=0):
    """Bootstrap standard error of the macro-F1 difference between two prediction vectors on the same records."""
    rng = np.random.default_rng(seed); n = len(y); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        out.append(f1_score(y[i], p_new[i], average="macro", labels=list(range(K)), zero_division=0)
                   - f1_score(y[i], p_old[i], average="macro", labels=list(range(K)), zero_division=0))
    return float(np.std(out) * 100)
