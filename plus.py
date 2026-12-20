"""LW-PGWGAN-IDS+ : improved generator and augmentation/open-set policy.

Changes relative to the specified LW-PGWGAN-IDS (models.GAN, kind="lw"):
  (1) Typed output heads. One-hot protocol/service/state groups use straight-through
      Gumbel-softmax (hard one-hot forward, soft gradient backward); binary flag
      features use straight-through relaxed Bernoulli. Continuous features stay linear.
  (2) Feature matching on the critic's penultimate layer only, normalized by its width
      (Salimans et al.), instead of the unnormalized sum over all layers.
  (3) Checkpoint selection by validation MMD^2 (every 5 epochs) instead of loss patience.
  (4) Critic noise filter (Eq. 12): a synthetic record of class c is kept only if its
      critic score is at least the 5th percentile of real validation records of c.
  (5) Open-set: off-manifold synthetic records (latent noise scaled by 3) whose critic
      score lies at least Delta = 1 below the minimum real validation score of their class
      are, by Eq. 12, at least one standardized unit from all those real records; they
      are labelled as an explicit "unknown" class.
"""
import time
import numpy as np
import jax, jax.numpy as jnp
import optax
from models import init_net, critic_apply, _lin, _lrelu, LAT, NBLOCKS
from metrics import mmd2


def _gen_logits(p, z, c, nb):
    h = _lrelu(_lin(p["in"], jnp.concatenate([z, c], 1)))
    for b in range(nb):
        h = _lrelu(h + _lin(p["blocks"][b]["b"], _lrelu(_lin(p["blocks"][b]["a"], h))))
    return _lin(p["out"], h)


class Heads:
    def __init__(self, meta, d):
        import json
        self.groups = [list(g) for g in json.loads(str(meta["groups"]))]
        ing = set(j for g in self.groups for j in g)
        self.bins = np.array([j for j in range(d) if meta["binary"][j] and j not in ing], int)
        self.mu = jnp.asarray(meta["mu"], jnp.float32); self.sd = jnp.asarray(meta["sd"], jnp.float32)

    def __call__(self, L, key, tau=0.5):
        out = L
        k1, k2 = jax.random.split(key)
        for gi, g in enumerate(self.groups):
            g = jnp.asarray(g)
            l = L[:, g]
            gum = -jnp.log(-jnp.log(jax.random.uniform(jax.random.fold_in(k1, gi), l.shape, minval=1e-6, maxval=1 - 1e-6)))
            soft = jax.nn.softmax((l + gum) / tau, axis=1)
            hard = jax.nn.one_hot(jnp.argmax(soft, 1), l.shape[1])
            v = hard + soft - jax.lax.stop_gradient(soft)
            out = out.at[:, g].set((v - self.mu[g]) / self.sd[g])
        if len(self.bins):
            b = jnp.asarray(self.bins)
            u = jax.random.uniform(k2, (L.shape[0], len(self.bins)), minval=1e-6, maxval=1 - 1e-6)
            s = jax.nn.sigmoid((L[:, b] + jnp.log(u) - jnp.log(1 - u)) / tau)
            v = (s > 0.5).astype(jnp.float32) + s - jax.lax.stop_gradient(s)
            out = out.at[:, b].set((v - self.mu[b]) / self.sd[b])
        return out


class GANPlus:
    def __init__(self, meta, d, k, seed, epochs=100, iters=15, batch=256, lam=10.0, beta=0.5,
                 n_critic=5, phases=3, eval_every=5):
        self.d, self.k, self.seed = d, k, seed
        self.E, self.I, self.B, self.lam, self.beta, self.nc = epochs, iters, batch, lam, beta, n_critic
        self.phases, self.eval_every = phases, eval_every
        self.heads = Heads(meta, d)
        kg, kd, self.key = jax.random.split(jax.random.PRNGKey(seed), 3)
        self.G = init_net(kg, LAT + k, d, False); self.D = init_net(kd, d + k, 1, True)
        self.optG = optax.adam(1e-4, b1=0.0, b2=0.9); self.optD = optax.adam(1e-4, b1=0.0, b2=0.9)
        self.sG, self.sD = self.optG.init(self.G), self.optD.init(self.D)
        self.log = []

    def _build(self, nb):
        heads, lam, beta, optD, optG = self.heads, self.lam, self.beta, self.optD, self.optG

        def gen(G, z, c, key): return heads(_gen_logits(G, z, c, nb), key)

        def d_loss(D, G, x, c, z, key):
            k0, k1, k2 = jax.random.split(key, 3)
            xf = jax.lax.stop_gradient(gen(G, z, c, k0))
            sr = critic_apply(D, x, c, nb, k1)[0]; sf = critic_apply(D, xf, c, nb, k1)[0]
            eps = jax.random.uniform(k2, (x.shape[0], 1)); xh = eps * x + (1 - eps) * xf
            g = jax.grad(lambda xx: critic_apply(D, xx, c, nb, k1)[0].sum())(xh)
            return sf.mean() - sr.mean() + lam * ((jnp.linalg.norm(g + 1e-12, axis=1) - 1) ** 2).mean(), sr.mean() - sf.mean()

        def g_loss(G, D, x, c, z, key):
            k0, k1 = jax.random.split(key)
            xf = gen(G, z, c, k0)
            sf, _, ef = critic_apply(D, xf, c, nb, k1)
            _, _, er = critic_apply(D, x, c, nb, k1)
            fm = ((jax.lax.stop_gradient(er.mean(0)) - ef.mean(0)) ** 2).mean()
            return -sf.mean() + beta * fm

        @jax.jit
        def step(G, D, sG, sD, xs, cs, key):
            dl = 0.0; w = 0.0
            for i in range(xs.shape[0]):
                key, kz, kk = jax.random.split(key, 3)
                (l, ww), gr = jax.value_and_grad(d_loss, has_aux=True)(D, G, xs[i], cs[i], jax.random.normal(kz, (xs.shape[1], LAT)), kk)
                up, sD = optD.update(gr, sD, D); D = optax.apply_updates(D, up); dl += l; w += ww
            key, kz, kk = jax.random.split(key, 3)
            gl, gr = jax.value_and_grad(g_loss)(G, D, xs[-1], cs[-1], jax.random.normal(kz, (xs.shape[1], LAT)), kk)
            up, sG = optG.update(gr, sG, G); G = optax.apply_updates(G, up)
            return G, D, sG, sD, dl / xs.shape[0], gl, w / xs.shape[0]

        @jax.jit
        def sample(G, z, c, key): return gen(G, z, c, key)
        return step, sample

    def fit(self, X, y, Xv, yv, aug):
        rng = np.random.default_rng(self.seed)
        cls = [c for c in range(self.k) if (y == c).any()]
        pools = [np.where(y == c)[0] for c in cls]
        t0 = time.time()
        per = [self.E // self.phases + (1 if i < self.E % self.phases else 0) for i in range(self.phases)]
        best = (np.inf, None); ep = 0
        for ph, n_ep in enumerate(per):
            nb = ph + 1
            step, self._sample = self._build(nb)
            for e in range(n_ep):
                gl_, dl_, w_ = [], [], []
                for it in range(self.I):
                    ci = rng.integers(0, len(pools), (self.nc, self.B)); idx = np.empty_like(ci)
                    for a in np.unique(ci):
                        m = ci == a; idx[m] = pools[a][rng.integers(0, len(pools[a]), m.sum())]
                    self.key, k = jax.random.split(self.key)
                    self.G, self.D, self.sG, self.sD, dl, gl, w = step(self.G, self.D, self.sG, self.sD, jnp.asarray(X[idx]),
                                                                       jnp.asarray(np.eye(self.k, dtype=np.float32)[y[idx]]), k)
                    gl_.append(float(gl)); dl_.append(float(dl)); w_.append(float(w))
                self.log.append((ep, float(np.mean(gl_)), float(np.mean(dl_)), float(np.mean(w_)), ph))
                ep += 1
                # checkpoint selection on validation MMD (only in the final phase, full capacity)
                if ph == self.phases - 1 and (e + 1) % self.eval_every == 0:
                    self.nb = nb
                    m = np.mean([mmd2(Xv[yv == c], self.sample(300, c), n=300, seed=0) for c in aug if (yv == c).sum() > 5])
                    if m < best[0]:
                        best = (m, (jax.tree_util.tree_map(lambda t: t, self.G), jax.tree_util.tree_map(lambda t: t, self.D)))
        self.nb = self.phases
        if best[1] is not None: self.G, self.D = best[1]
        self.best_val_mmd = float(best[0]); self.train_time = time.time() - t0
        return self

    def sample(self, n, c, scale=1.0):
        self.key, k1, k2 = jax.random.split(self.key, 3)
        z = jax.random.normal(k1, (n, LAT)) * scale
        cc = jnp.asarray(np.eye(self.k, dtype=np.float32)[np.full(n, c)])
        return np.asarray(self._sample(self.G, z, cc, k2))

    def score(self, X, c):
        cc = jnp.asarray(np.eye(self.k, dtype=np.float32)[np.full(len(X), c)])
        return np.asarray(critic_apply(self.D, jnp.asarray(X), cc, self.nb)[0])

    def embed(self, X, y):
        c = jnp.asarray(np.eye(self.k, dtype=np.float32)[y])
        return np.asarray(critic_apply(self.D, jnp.asarray(X), c, self.nb)[2])

    # ---- (4) noise filter and (5) open-set negatives
    def filtered_pool(self, c, n, Xv, yv, q=5.0):
        thr = np.percentile(self.score(Xv[yv == c], c), q) if (yv == c).sum() > 5 else -np.inf
        out, tries = [], 0
        while sum(len(o) for o in out) < n and tries < 6:
            S = self.sample(max(2 * n, 64), c); out.append(S[self.score(S, c) >= thr]); tries += 1
        P = np.vstack(out) if out else np.zeros((0, self.d))
        return P[:n], thr

    def unknown_samples(self, n, Xv, yv, classes, delta=1.0, scale=3.0):
        rng = np.random.default_rng(self.seed); out = []
        per = int(np.ceil(n / len(classes)))
        for c in classes:
            if (yv == c).sum() < 2: continue
            smin = self.score(Xv[yv == c], c).min()
            got, tries = [], 0
            while sum(len(g) for g in got) < per and tries < 8:
                S = self.sample(4 * per, c, scale=scale); got.append(S[self.score(S, c) <= smin - delta]); tries += 1
            if got: out.append(np.vstack(got)[:per])
        U = np.vstack(out) if out else np.zeros((0, self.d))
        return U[rng.permutation(len(U))][:n]


# ---------------------------------------------------------------------------------------
# (6) Critic-refined interpolation generator (LW-PGWGAN-IDS+, final form).
# x_tilde = x_a + lam (x_b - x_a) + r,  with x_a a real anchor of class c, x_b one of its
# 5 nearest same-class neighbours, lam ~ U(0,1), and r = G(z, c, x_a, x_b, lam) a learned
# residual on the continuous features. Categorical and binary features are copied from
# x_a (lam < 0.5) or x_b, so they are always valid. The critic and gradient penalty are
# those of the WGAN-GP; a penalty gamma * mean(r^2) keeps the residual small, so the
# generator reduces to SMOTE when the critic has nothing to correct.
class GANRefine(GANPlus):
    ZDIM = 16

    def __init__(self, meta, d, k, seed, gamma=1.0, **kw):
        super().__init__(meta, d, k, seed, **kw)
        self.gamma = gamma
        disc = np.zeros(d, bool)
        for g in self.heads.groups: disc[g] = True
        disc[self.heads.bins] = True
        self.cont = jnp.asarray(~disc, jnp.float32)
        kg = jax.random.fold_in(jax.random.PRNGKey(seed), 99)
        self.G = init_net(kg, self.ZDIM + k + 2 * d + 1, d, False)
        self.G["out"]["w"] = self.G["out"]["w"] * 0.1
        self.sG = self.optG.init(self.G)

    def _compose(self, G, z, c, xa, xb, lam, nb):
        r = _gen_logits(G, jnp.concatenate([z, xa, xb, lam], 1), c, nb) * self.cont
        interp = xa + lam * (xb - xa)
        disc = jnp.where(lam < 0.5, xa, xb)
        return self.cont * interp + (1 - self.cont) * disc + r, r

    def _build(self, nb):
        lam_gp, beta, gamma, optD, optG = self.lam, self.beta, self.gamma, self.optD, self.optG
        comp = lambda G, z, c, xa, xb, l: self._compose(G, z, c, xa, xb, l, nb)

        def d_loss(D, G, x, c, z, xa, xb, l, key):
            k1, k2 = jax.random.split(key)
            xf = jax.lax.stop_gradient(comp(G, z, c, xa, xb, l)[0])
            sr = critic_apply(D, x, c, nb, k1)[0]; sf = critic_apply(D, xf, c, nb, k1)[0]
            eps = jax.random.uniform(k2, (x.shape[0], 1)); xh = eps * x + (1 - eps) * xf
            g = jax.grad(lambda xx: critic_apply(D, xx, c, nb, k1)[0].sum())(xh)
            return sf.mean() - sr.mean() + lam_gp * ((jnp.linalg.norm(g + 1e-12, axis=1) - 1) ** 2).mean(), sr.mean() - sf.mean()

        def g_loss(G, D, x, c, z, xa, xb, l, key):
            xf, r = comp(G, z, c, xa, xb, l)
            sf, _, ef = critic_apply(D, xf, c, nb, key)
            _, _, er = critic_apply(D, x, c, nb, key)
            fm = ((jax.lax.stop_gradient(er.mean(0)) - ef.mean(0)) ** 2).mean()
            return -sf.mean() + beta * fm + gamma * (r ** 2).mean()

        @jax.jit
        def step(G, D, sG, sD, xs, cs, xas, xbs, ls, key):
            dl = 0.0; w = 0.0
            for i in range(xs.shape[0]):
                key, kz, kk = jax.random.split(key, 3)
                z = jax.random.normal(kz, (xs.shape[1], self.ZDIM))
                (lo, ww), gr = jax.value_and_grad(d_loss, has_aux=True)(D, G, xs[i], cs[i], z, xas[i], xbs[i], ls[i], kk)
                up, sD = optD.update(gr, sD, D); D = optax.apply_updates(D, up); dl += lo; w += ww
            key, kz, kk = jax.random.split(key, 3)
            z = jax.random.normal(kz, (xs.shape[1], self.ZDIM))
            gl, gr = jax.value_and_grad(g_loss)(G, D, xs[-1], cs[-1], z, xas[-1], xbs[-1], ls[-1], kk)
            up, sG = optG.update(gr, sG, G); G = optax.apply_updates(G, up)
            return G, D, sG, sD, dl / xs.shape[0], gl, w / xs.shape[0]

        @jax.jit
        def sample(G, z, c, xa, xb, l): return comp(G, z, c, xa, xb, l)[0]
        return step, sample

    def _neighbours(self, X, y):
        from sklearn.neighbors import NearestNeighbors
        self.nbr = {}
        for c in np.unique(y):
            Xi = X[y == c]; kk = min(6, len(Xi))
            ind = NearestNeighbors(n_neighbors=kk).fit(Xi).kneighbors(Xi)[1][:, 1:] if kk > 1 else np.zeros((len(Xi), 1), int)
            self.nbr[c] = (Xi, ind)

    def _pairs(self, rng, cls_idx):
        xa = np.empty((len(cls_idx), self.d), np.float32); xb = np.empty_like(xa)
        for c in np.unique(cls_idx):
            m = cls_idx == c; Xi, ind = self.nbr[c]
            a = rng.integers(0, len(Xi), m.sum()); b = ind[a, rng.integers(0, ind.shape[1], m.sum())]
            xa[m] = Xi[a]; xb[m] = Xi[b]
        return xa, xb

    def fit(self, X, y, Xv, yv, aug):
        rng = np.random.default_rng(self.seed); self._neighbours(X, y)
        cls = [c for c in range(self.k) if (y == c).any()]
        pools = [np.where(y == c)[0] for c in cls]
        t0 = time.time(); best = (np.inf, None); ep = 0
        per = [self.E // self.phases + (1 if i < self.E % self.phases else 0) for i in range(self.phases)]
        for ph, n_ep in enumerate(per):
            nb = ph + 1; step, self._sample = self._build(nb)
            for e in range(n_ep):
                gl_, dl_, w_ = [], [], []
                for it in range(self.I):
                    ci = rng.integers(0, len(pools), (self.nc, self.B)); idx = np.empty_like(ci)
                    for a in np.unique(ci):
                        m = ci == a; idx[m] = pools[a][rng.integers(0, len(pools[a]), m.sum())]
                    yc = y[idx]
                    xa, xb = self._pairs(rng, yc.reshape(-1)); xa = xa.reshape(self.nc, self.B, -1); xb = xb.reshape(self.nc, self.B, -1)
                    lam = rng.random((self.nc, self.B, 1)).astype(np.float32)
                    self.key, k = jax.random.split(self.key)
                    self.G, self.D, self.sG, self.sD, dl, gl, w = step(self.G, self.D, self.sG, self.sD, jnp.asarray(X[idx]),
                        jnp.asarray(np.eye(self.k, dtype=np.float32)[yc]), jnp.asarray(xa), jnp.asarray(xb), jnp.asarray(lam), k)
                    gl_.append(float(gl)); dl_.append(float(dl)); w_.append(float(w))
                self.log.append((ep, float(np.mean(gl_)), float(np.mean(dl_)), float(np.mean(w_)), ph)); ep += 1
                if ph == self.phases - 1 and (e + 1) % self.eval_every == 0:
                    self.nb = nb
                    m = np.mean([mmd2(Xv[yv == c], self.sample(300, c), n=300, seed=0) for c in aug if (yv == c).sum() > 5])
                    if m < best[0]:
                        best = (m, (jax.tree_util.tree_map(lambda t: t, self.G), jax.tree_util.tree_map(lambda t: t, self.D)))
        self.nb = self.phases
        if best[1] is not None: self.G, self.D = best[1]
        self.best_val_mmd = float(best[0]); self.train_time = time.time() - t0
        return self

    def sample(self, n, c, scale=1.0):
        rng = np.random.default_rng(int(jax.random.randint(self.key, (), 0, 2**31 - 1)))
        self.key, k1 = jax.random.split(self.key)
        xa, xb = self._pairs(rng, np.full(n, c))
        lam = rng.random((n, 1)).astype(np.float32)
        z = jax.random.normal(k1, (n, self.ZDIM)) * scale
        cc = jnp.asarray(np.eye(self.k, dtype=np.float32)[np.full(n, c)])
        out = np.asarray(self._sample(self.G, z, cc, jnp.asarray(xa), jnp.asarray(xb), jnp.asarray(lam)))
        if scale != 1.0:  # off-manifold probes for the open-set class: push away from the anchor
            out = out + (scale - 1.0) * (out - xa) + np.asarray(jax.random.normal(k1, out.shape)) * (scale - 1.0) * 0.5 * np.asarray(self.cont)
        return out
