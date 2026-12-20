"""Generative models (JAX) and the IDS ensemble used in the reproduction.

Generators
  lw      : progressive conditional WGAN-GP + feature matching (LW-PGWGAN-IDS)
  noprog  : lw without progressive growth (all residual blocks from the start)
  nogp    : lw with the gradient penalty replaced by weight clipping (c = 0.01)
  nofm    : lw without feature matching
  nocond  : lw trained unconditionally on minority data; labels by a real-data RF
  wgangp  : conditional WGAN-GP, static capacity, no feature matching
  cgan    : conditional GAN with the non-saturating cross-entropy loss
  vanilla : unconditional cross-entropy GAN on minority data; labels by a real-data RF
  cvae    : conditional variational autoencoder
"""
import time
import numpy as np
import jax, jax.numpy as jnp
import optax

LAT = 64
WIDTH, RES_HID = 256, 512
NBLOCKS = 3


def _dense(key, i, o, zero=False):
    w = jnp.zeros((i, o)) if zero else jax.random.normal(key, (i, o)) * jnp.sqrt(2.0 / i)
    return {"w": w, "b": jnp.zeros(o)}


def _lin(p, x): return x @ p["w"] + p["b"]
def _lrelu(x): return jnp.where(x > 0, x, 0.2 * x)


def init_net(key, din, dout, critic):
    ks = jax.random.split(key, 4 + 2 * NBLOCKS)
    p = {"in": _dense(ks[0], din, WIDTH), "blocks": []}
    for b in range(NBLOCKS):
        # second layer of each residual block starts at zero, so a new block is an identity
        p["blocks"].append({"a": _dense(ks[1 + 2 * b], WIDTH, RES_HID),
                            "b": _dense(ks[2 + 2 * b], RES_HID, WIDTH, zero=True)})
    if critic:
        p["pen"] = _dense(ks[-2], WIDTH, 128)
        p["out"] = _dense(ks[-1], 128, 1)
    else:
        p["out"] = _dense(ks[-1], WIDTH, dout)
    return p


def gen_apply(p, z, c, nb):
    h = _lrelu(_lin(p["in"], jnp.concatenate([z, c], 1)))
    for b in range(nb):
        h = h + _lin(p["blocks"][b]["b"], _lrelu(_lin(p["blocks"][b]["a"], h)))
        h = _lrelu(h)
    return _lin(p["out"], h)


def critic_apply(p, x, c, nb, key=None, drop=0.3):
    feats = []
    h = _lrelu(_lin(p["in"], jnp.concatenate([x, c], 1)))
    if key is not None:
        key, k = jax.random.split(key); h = h * jax.random.bernoulli(k, 1 - drop, h.shape) / (1 - drop)
    feats.append(h)
    for b in range(nb):
        h = _lrelu(h + _lin(p["blocks"][b]["b"], _lrelu(_lin(p["blocks"][b]["a"], h))))
        feats.append(h)
    e = _lrelu(_lin(p["pen"], h))
    feats.append(e)
    return _lin(p["out"], e)[:, 0], feats, e


CFG = {
    "lw":      dict(loss="wgan", gp=True,  fm=True,  prog=True,  cond=True),
    "noprog":  dict(loss="wgan", gp=True,  fm=True,  prog=False, cond=True),
    "nogp":    dict(loss="wgan", gp=False, fm=True,  prog=True,  cond=True),
    "nofm":    dict(loss="wgan", gp=True,  fm=False, prog=True,  cond=True),
    "nocond":  dict(loss="wgan", gp=True,  fm=True,  prog=True,  cond=False),
    "wgangp":  dict(loss="wgan", gp=True,  fm=False, prog=False, cond=True),
    "cgan":    dict(loss="bce",  gp=False, fm=False, prog=False, cond=True),
    "vanilla": dict(loss="bce",  gp=False, fm=False, prog=False, cond=False),
}


class GAN:
    """Train with E epochs x I iterations; each iteration = n_c critic steps + 1 generator step."""

    def __init__(self, kind, d, k, seed, epochs=100, iters=30, batch=256, lam=10.0, beta=0.5,
                 n_critic=5, phases=3, patience=20, tol=0.01):
        self.kind, self.cfg = kind, CFG[kind]
        self.d, self.k = d, (k if CFG[kind]["cond"] else 0)
        self.seed, self.E, self.I, self.B = seed, epochs, iters, batch
        self.lam, self.beta = lam, beta
        self.nc = n_critic if self.cfg["loss"] == "wgan" else 1
        self.phases = phases if self.cfg["prog"] else 1
        self.patience, self.tol = patience, tol
        key = jax.random.PRNGKey(seed)
        kg, kd, self.key = jax.random.split(key, 3)
        self.G = init_net(kg, LAT + self.k, d, False)
        self.D = init_net(kd, d + self.k, 1, True)
        if self.cfg["loss"] == "wgan":
            self.optG = optax.adam(1e-4, b1=0.0, b2=0.9); self.optD = optax.adam(1e-4, b1=0.0, b2=0.9)
        else:
            self.optG = optax.adam(2e-4, b1=0.5); self.optD = optax.adam(2e-4, b1=0.5)
        self.sG, self.sD = self.optG.init(self.G), self.optD.init(self.D)
        self._steps = {}
        self.log = []

    # ------------------------------------------------------------------ losses
    def _build(self, nb):
        cfg, lam, beta = self.cfg, self.lam, self.beta

        def d_loss(D, G, x, c, z, key):
            k1, k2, k3 = jax.random.split(key, 3)
            xf = jax.lax.stop_gradient(gen_apply(G, z, c, nb))
            sr, _, _ = critic_apply(D, x, c, nb, k1)
            sf, _, _ = critic_apply(D, xf, c, nb, k1)
            if cfg["loss"] == "wgan":
                loss = sf.mean() - sr.mean()
                if cfg["gp"]:
                    eps = jax.random.uniform(k2, (x.shape[0], 1))
                    xh = eps * x + (1 - eps) * xf
                    # samples are independent, so d(sum of scores)/d(x_hat) gives per-sample gradients
                    g = jax.grad(lambda xx: critic_apply(D, xx, c, nb, k1)[0].sum())(xh)
                    loss = loss + lam * ((jnp.linalg.norm(g + 1e-12, axis=1) - 1) ** 2).mean()
                return loss, sr.mean() - sf.mean()
            loss = optax.sigmoid_binary_cross_entropy(sr, 1.0).mean() + \
                optax.sigmoid_binary_cross_entropy(sf, 0.0).mean()
            return loss, sr.mean() - sf.mean()

        def g_loss(G, D, x, c, z, key):
            xf = gen_apply(G, z, c, nb)
            sf, ff, _ = critic_apply(D, xf, c, nb, key)
            if cfg["loss"] == "wgan":
                loss = -sf.mean()
            else:
                loss = optax.sigmoid_binary_cross_entropy(sf, 1.0).mean()
            if cfg["fm"]:
                _, fr, _ = critic_apply(D, x, c, nb, key)
                loss = loss + beta * sum(((jax.lax.stop_gradient(a.mean(0)) - b.mean(0)) ** 2).sum()
                                         for a, b in zip(fr, ff))
            return loss

        optD, optG, clip = self.optD, self.optG, (cfg["loss"] == "wgan" and not cfg["gp"])

        @jax.jit
        def step(G, D, sG, sD, xs, cs, key):
            dl = 0.0; west = 0.0
            for i in range(xs.shape[0]):
                key, kz, kk = jax.random.split(key, 3)
                z = jax.random.normal(kz, (xs.shape[1], LAT))
                (l, w), gr = jax.value_and_grad(d_loss, has_aux=True)(D, G, xs[i], cs[i], z, kk)
                up, sD = optD.update(gr, sD, D); D = optax.apply_updates(D, up)
                if clip:
                    D = jax.tree_util.tree_map(lambda t: jnp.clip(t, -0.01, 0.01), D)
                dl += l; west += w
            key, kz, kk = jax.random.split(key, 3)
            z = jax.random.normal(kz, (xs.shape[1], LAT))
            gl, gr = jax.value_and_grad(g_loss)(G, D, xs[-1], cs[-1], z, kk)
            up, sG = optG.update(gr, sG, G); G = optax.apply_updates(G, up)
            return G, D, sG, sD, dl / xs.shape[0], gl, west / xs.shape[0]
        return step

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, classes_to_model=None):
        rng = np.random.default_rng(self.seed)
        if self.cfg["cond"]:
            pools = [np.where(y == c)[0] for c in range(self.k)]
            pools = [p for p in pools if len(p)]
            cls_ids = [c for c in range(self.k) if (y == c).any()]
        else:
            pools = [np.where(np.isin(y, classes_to_model))[0]]
            cls_ids = [None]
        t0 = time.time()
        per_phase = [self.E // self.phases + (1 if i < self.E % self.phases else 0) for i in range(self.phases)]
        epoch = 0
        for ph, ep_n in enumerate(per_phase):
            nb = (ph + 1) if self.cfg["prog"] else NBLOCKS
            if self.cfg["prog"]:
                nb = ph + 1 + (NBLOCKS - self.phases)
            step = self._steps.setdefault(nb, self._build(nb))
            best, wait = np.inf, 0
            for e in range(ep_n):
                gls, dls, ws = [], [], []
                for it in range(self.I):
                    # class-balanced real batches
                    ci = rng.integers(0, len(pools), (self.nc, self.B))
                    idx = np.empty_like(ci)
                    for a in np.unique(ci):
                        m = ci == a
                        idx[m] = pools[a][rng.integers(0, len(pools[a]), m.sum())]
                    xs = X[idx]
                    if self.cfg["cond"]:
                        cs = np.eye(self.k, dtype=np.float32)[y[idx]]
                    else:
                        cs = np.zeros((self.nc, self.B, 0), np.float32)
                    self.key, k = jax.random.split(self.key)
                    self.G, self.D, self.sG, self.sD, dl, gl, w = step(self.G, self.D, self.sG, self.sD,
                                                                       jnp.asarray(xs), jnp.asarray(cs), k)
                    gls.append(float(gl)); dls.append(float(dl)); ws.append(float(w))
                g = float(np.mean(gls))
                self.log.append((epoch, g, float(np.mean(dls)), float(np.mean(ws)), ph))
                epoch += 1
                if g < best - self.tol: best, wait = g, 0
                else: wait += 1
                if wait >= self.patience: break
            self.nb = nb
        self.train_time = time.time() - t0
        return self

    def sample(self, n, c):
        self.key, k = jax.random.split(self.key)
        z = jax.random.normal(k, (n, LAT))
        cc = jnp.asarray(np.eye(self.k, dtype=np.float32)[np.full(n, c)]) if self.cfg["cond"] else jnp.zeros((n, 0))
        return np.asarray(gen_apply(self.G, z, cc, self.nb))

    def sample_uncond(self, n):
        self.key, k = jax.random.split(self.key)
        return np.asarray(gen_apply(self.G, jax.random.normal(k, (n, LAT)), jnp.zeros((n, 0)), self.nb))

    def embed(self, X, y):
        """Penultimate critic activations (128-d), used as the FID embedding."""
        c = jnp.asarray(np.eye(self.k, dtype=np.float32)[y]) if self.cfg["cond"] else jnp.zeros((len(X), 0))
        out = []
        for i in range(0, len(X), 4096):
            out.append(np.asarray(critic_apply(self.D, jnp.asarray(X[i:i + 4096]), c[i:i + 4096], self.nb)[2]))
        return np.vstack(out)


class CVAE:
    def __init__(self, d, k, seed, steps=3000, batch=256, latent=32, stable=False):
        self.d, self.k, self.seed, self.steps, self.B, self.L = d, k, seed, steps, batch, latent
        self.stable = stable
        ks = jax.random.split(jax.random.PRNGKey(seed), 6)
        self.P = {"e1": _dense(ks[0], d + k, 256), "e2": _dense(ks[1], 256, 128),
                  "mu": _dense(ks[2], 128, latent), "lv": _dense(ks[3], 128, latent),
                  "d1": _dense(ks[4], latent + k, 128), "d2": _dense(ks[5], 128, 256),
                  "o": _dense(jax.random.PRNGKey(seed + 7), 256, d)}
        self.opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(1e-3)) if stable else optax.adam(1e-3)
        self.s = self.opt.init(self.P)
        self.key = jax.random.PRNGKey(seed + 1)
        self.log = []

    @staticmethod
    def _dec(P, z, c):
        h = _lrelu(_lin(P["d1"], jnp.concatenate([z, c], 1))); h = _lrelu(_lin(P["d2"], h))
        return _lin(P["o"], h)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        pools = [np.where(y == c)[0] for c in range(self.k) if (y == c).any()]
        opt, dec, stable = self.opt, self._dec, self.stable

        def loss(P, x, c, key):
            h = _lrelu(_lin(P["e1"], jnp.concatenate([x, c], 1))); h = _lrelu(_lin(P["e2"], h))
            mu, lv = _lin(P["mu"], h), _lin(P["lv"], h)
            if stable: lv = jnp.clip(lv, -8.0, 8.0)
            z = mu + jnp.exp(0.5 * lv) * jax.random.normal(key, mu.shape)
            rec = ((dec(P, z, c) - x) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - jnp.exp(lv)).sum(1)).mean()
            return rec + kl

        @jax.jit
        def step(P, s, x, c, key):
            l, g = jax.value_and_grad(loss)(P, x, c, key)
            u, s = opt.update(g, s, P); return optax.apply_updates(P, u), s, l
        t0 = time.time()
        for i in range(self.steps):
            a = rng.integers(0, len(pools), self.B)
            idx = np.empty_like(a)
            for j in np.unique(a):
                m = a == j
                idx[m] = pools[j][rng.integers(0, len(pools[j]), m.sum())]
            self.key, k = jax.random.split(self.key)
            self.P, self.s, l = step(self.P, self.s, jnp.asarray(X[idx]),
                                     jnp.asarray(np.eye(self.k, dtype=np.float32)[y[idx]]), k)
            if i % 100 == 0: self.log.append(float(l))
        self.train_time = time.time() - t0
        if not self.stable and not all(bool(jnp.isfinite(v).all()) for v in jax.tree_util.tree_leaves(self.P)):
            # diverged (log-variance overflow on heavy-tailed features): retrain with clamping + grad clipping
            fresh = CVAE(self.d, self.k, self.seed, self.steps, self.B, self.L, stable=True).fit(X, y)
            self.__dict__.update(fresh.__dict__); self.diverged_first = True
        return self

    def sample(self, n, c):
        self.key, k = jax.random.split(self.key)
        z = jax.random.normal(k, (n, self.L))
        return np.asarray(self._dec(self.P, z, jnp.asarray(np.eye(self.k, dtype=np.float32)[np.full(n, c)])))


# ---------------------------------------------------------------------- IDS ensemble
class Ensemble:
    """RF(200) + HistGradientBoosting(lr 0.05) + MLP[256,128]; soft vote weighted by val macro-F1."""

    def __init__(self, seed, class_weight=None):
        from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
        from sklearn.neural_network import MLPClassifier
        self.models = [
            RandomForestClassifier(n_estimators=200, n_jobs=2, random_state=seed, class_weight=class_weight),
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, early_stopping=True,
                                           random_state=seed, class_weight=class_weight),
            MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=60, early_stopping=True,
                          random_state=seed)]

    def fit(self, X, y, Xv, yv, n_classes):
        from sklearn.metrics import f1_score
        self.K = n_classes
        w = []
        for m in self.models:
            m.fit(X, y)
            w.append(f1_score(yv, m.predict(Xv), average="macro"))
        w = np.asarray(w); self.w = w / w.sum()
        return self

    def proba(self, X):
        P = np.zeros((len(X), self.K))
        for w, m in zip(self.w, self.models):
            P[:, m.classes_] += w * m.predict_proba(X)
        return P

    def predict(self, X):
        return self.proba(X).argmax(1)
