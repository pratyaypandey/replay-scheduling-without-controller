"""General shared model M2 for the theory pillars (see MODEL2.md).

Quadratic tasks with arbitrary (possibly non-commuting) Hessians, replacement replay with a
time-varying ratio lam_t, heavy ball in the PyTorch convention, any lr schedule, optional finite
buffer, optional minibatch noise (exact per-sample sampling, and exact moment recursion), and
multi-phase streams. Reduces exactly to model.py when H_o = H_n (checked in checks/model2_check.py).

Conventions (MODEL2.md has the full statement):
  a component c has gradient  g_c(theta) = H_c theta - f_c   (f_c = H_c opt_c);
  phase step t:  g_t = lam_t g_old(theta_t) + (1 - lam_t) g_new(theta_t),
                 g_old = sum_j pi_j g_{old_j};
                 v_{t+1} = beta v_t + g_t (+ xi_t),  theta_{t+1} = theta_t - eta_t v_{t+1};
  objective      F(theta) = sum_j w_j 1/2 (theta - opt_j)^T H_j (theta - opt_j)   (no constants).
"""
from dataclasses import dataclass, field
import numpy as np

from model import cosine, constant, step, warmup_cosine, reversed_cosine, SCHEDULES, ramp, window  # noqa: F401


# ------------------------------------------------------------------ components
def _sqrtm_psd(H):
    e, V = np.linalg.eigh(H)
    return (V * np.sqrt(np.clip(e, 0, None))) @ V.T


class Task:
    """Population linear-regression task: x ~ N(0, H), y = <x, opt> + eps, eps ~ N(0, sigma2).
    Loss 1/2 (theta - opt)^T H (theta - opt) (+ sigma2/2, dropped). Gradient H theta - f."""

    def __init__(self, H, opt, sigma2=0.0):
        self.H = np.asarray(H, float)
        self.opt = np.asarray(opt, float)
        self.f = self.H @ self.opt
        self.sigma2 = float(sigma2)
        self._L = None

    def g2(self, mu, S):
        """E[g g^T] of ONE per-sample gradient g = x (x.theta - y), averaged over x, eps and over
        theta with mean mu, second moment S = E[theta theta^T] (Gaussian 4th moment, exact)."""
        o = self.opt
        Sr = S - np.outer(mu, o) - np.outer(o, mu) + np.outer(o, o)
        H = self.H
        return 2 * H @ Sr @ H + (np.trace(H @ Sr) + self.sigma2) * H

    def sample(self, rng, shape):
        if self._L is None:
            self._L = _sqrtm_psd(self.H)
        x = rng.standard_normal(shape + (self.H.shape[0],)) @ self._L.T
        y = x @ self.opt + np.sqrt(self.sigma2) * rng.standard_normal(shape)
        return x, y


class Buffer:
    """Finite buffer of m stored examples (rows of X, labels Y); empirical loss |X theta - Y|^2/(2m)
    = 1/2 (theta - opt)^T H (theta - opt) + const with H = X^T X/m (Hhat), opt = X^+ Y (ahat, min norm)."""

    def __init__(self, X, Y):
        self.X = np.asarray(X, float)
        self.Y = np.asarray(Y, float)
        self.m = self.X.shape[0]
        self.H = self.X.T @ self.X / self.m
        self.f = self.X.T @ self.Y / self.m        # = H @ opt exactly
        self.opt = np.linalg.pinv(self.X) @ self.Y

    def g2(self, mu, S):
        """E[g g^T] for one example drawn uniformly from the buffer: mean_j (x_j.theta - y_j)^2 x_j x_j^T."""
        X, Y = self.X, self.Y
        s = np.einsum('jd,de,je->j', X, S, X) - 2 * Y * (X @ mu) + Y ** 2
        return (X * s[:, None]).T @ X / self.m

    def sample(self, rng, shape):
        idx = rng.integers(self.m, size=shape)
        return self.X[idx], self.Y[idx]


def sample_buffer(rng, task, m):
    """Draw a finite buffer of m iid examples from a population Task (T4's (B))."""
    x, y = task.sample(rng, (m,))
    return Buffer(x, y)


# ------------------------------------------------------------------ phases and objective
@dataclass
class Phase:
    """One task's training: R = len(lam) steps on `new`, replaying the `old` pool with ratio lam_t.
    old: a component or a list; pi: replay mixture over the old pool (default equal).
    reset_v: zero the velocity at the start of the phase (fresh optimizer)."""
    new: object
    old: object
    lam: np.ndarray
    eta: np.ndarray
    beta: float = 0.9
    pi: object = None
    reset_v: bool = False
    _cache: dict = field(default_factory=dict, repr=False)

    def olds(self):
        return self.old if isinstance(self.old, (list, tuple)) else [self.old]

    def weights(self):
        k = len(self.olds())
        return np.full(k, 1.0 / k) if self.pi is None else np.asarray(self.pi, float)

    def mats(self):
        """(Ho, fo, Hn, fn): effective old quadratic (pi-mixture) and new quadratic."""
        if not self._cache:
            pi = self.weights()
            Ho = sum(p * c.H for p, c in zip(pi, self.olds()))
            fo = sum(p * c.f for p, c in zip(pi, self.olds()))
            self._cache.update(m=(Ho, fo, self.new.H, self.new.f))
        return self._cache['m']

    def components(self, t):
        """[(prob, component)] of the per-sample mixture at step t: old_j w.p. lam pi_j, new w.p. 1 - lam."""
        lam = float(np.real(self.lam[t]))
        return [(lam * p, c) for p, c in zip(self.weights(), self.olds())] + [(1 - lam, self.new)]


class Objective:
    """F(theta) = sum_j w_j 1/2 (theta - opt_j)^T H_j (theta - opt_j). Tasks are population components."""

    def __init__(self, tasks, weights):
        self.tasks, self.w = list(tasks), np.asarray(weights, float)
        self.Q = sum(w * t.H for w, t in zip(self.w, self.tasks))
        self.q = sum(w * t.f for w, t in zip(self.w, self.tasks))
        self.const = sum(w * t.opt @ t.H @ t.opt for w, t in zip(self.w, self.tasks)) / 2

    def __call__(self, theta):
        """Exact F; theta may be (..., d) (vectorized) or complex (complex-step)."""
        th = np.asarray(theta)
        return .5 * np.einsum('...d,de,...e->...', th, self.Q, th) - th @ self.q + self.const

    def grad(self, theta):
        return self.Q @ theta - self.q

    def expected(self, mean, cov):
        """E[F] for theta with the given mean and covariance (exact: F is quadratic)."""
        return self(mean) + .5 * np.trace(self.Q @ cov)


# ------------------------------------------------------------------ constructors
def two_task(Ho, a, Hn, b, lam, eta, w, beta=.9, buffer=None, sigma2_o=0.0, sigma2_n=0.0):
    """Single boundary: (phases, objective). Replay uses `buffer` (a Buffer) if given, else the population
    old task. Objective F = w L_old + (1 - w) L_new with POPULATION losses. Start: theta0 = a, v0 = 0
    is the caller's choice (pass to simulate)."""
    told, tnew = Task(Ho, a, sigma2_o), Task(Hn, b, sigma2_n)
    ph = Phase(new=tnew, old=told if buffer is None else buffer, lam=np.asarray(lam), eta=np.asarray(eta), beta=beta)
    return [ph], Objective([told, tnew], [w, 1 - w])


def stream(tasks, lams, etas, weights=None, beta=.9, buffers=None, reset_v=False, pis=None):
    """K-task stream: phase k = 1..K-1 trains tasks[k] while replaying tasks[:k] (or buffers[:k]).
    lams, etas: lists of K-1 schedules. weights: objective weights over all K tasks (default equal).
    The learner is assumed to start at the end of task 0 (caller passes theta0)."""
    K = len(tasks)
    pools = tasks if buffers is None else buffers
    phases = [Phase(new=tasks[k], old=list(pools[:k]), lam=np.asarray(lams[k - 1]), eta=np.asarray(etas[k - 1]),
                    beta=beta, pi=None if pis is None else pis[k - 1], reset_v=reset_v) for k in range(1, K)]
    w = np.full(K, 1.0 / K) if weights is None else weights
    return phases, Objective(tasks, w)


# ------------------------------------------------------------------ deterministic dynamics
def simulate(phases, theta0, v0=None, path=False):
    """Deterministic (expected-gradient) forward run. theta0: (d,) or (..., d) batch; complex allowed.
    Returns theta_end, v_end (and, if path, the list of per-phase arrays of theta_t, t = 0..R-1)."""
    th = np.asarray(theta0)
    v = np.zeros_like(th) if v0 is None else np.asarray(v0) + 0 * th
    dt = np.result_type(th, *[p.lam for p in phases])
    th, v = th.astype(dt), v.astype(dt)
    paths = []
    for ph in phases:
        Ho, fo, Hn, fn = ph.mats()
        if ph.reset_v:
            v = np.zeros_like(v)
        R = len(ph.lam)
        if path:
            P = np.empty((R,) + th.shape, dt)
        for t in range(R):
            if path:
                P[t] = th
            gn = th @ Hn.T - fn
            g = gn + ph.lam[t] * (th @ Ho.T - fo - gn)
            v = ph.beta * v + g
            th = th - ph.eta[t] * v
        if path:
            paths.append(P)
    return (th, v, paths) if path else (th, v)


def grad_lam(phases, objective, theta0, v0=None):
    """Exact F and dF/dlam_s for every step of every phase, by the backward costate of the bilinear
    dynamics. Returns (F, [dF/dlam per phase], dF/dtheta0, dF/dv0).

    With p_{t+1} = (p_theta, p_v) = dF/d(theta_{t+1}, v_{t+1}) and q = p_v - eta_t p_theta:
        dF/dlam_t = q . delta_t,   delta_t = g_old(theta_t) - g_new(theta_t),
        p_theta <- p_theta + K_t^T q,   p_v <- beta q,     K_t = Hn + lam_t (Ho - Hn).
    A velocity reset at a phase start sets p_v = 0 before entering the previous phase."""
    thT, _, paths = simulate(phases, theta0, v0, path=True)
    pth = objective.grad(thT)
    pv = np.zeros_like(pth)
    grads = [None] * len(phases)
    for k in range(len(phases) - 1, -1, -1):
        ph = phases[k]
        Ho, fo, Hn, fn = ph.mats()
        D, e = Ho - Hn, fo - fn
        TH = paths[k]
        delta = TH @ D.T - e                                  # (R, d)
        out = np.empty(len(ph.lam), np.result_type(pth, delta))
        for t in range(len(ph.lam) - 1, -1, -1):
            q = pv - ph.eta[t] * pth
            out[t] = q @ delta[t]
            pth = pth + (Hn + ph.lam[t] * D).T @ q
            pv = ph.beta * q
        grads[k] = out
        if ph.reset_v:
            pv = np.zeros_like(pv)
    return objective(thT), grads, pth, pv


# ------------------------------------------------------------------ minibatch noise
def grad_noise_cov(ph, t, mu, S=None, b=1):
    """Covariance of the minibatch-mean gradient noise xi at step t of phase ph, batch size b, each sample
    drawn iid from the mixture (old_j w.p. lam pi_j, new w.p. 1 - lam). Conditional on theta = mu if S is
    None; otherwise averaged over theta with mean mu and second moment S. For one old component it equals
        [ lam Sigma_o + (1 - lam) Sigma_n + lam (1 - lam)(g_o - g_n)(g_o - g_n)^T ] / b."""
    mu = np.asarray(mu, float)
    S = np.outer(mu, mu) if S is None else S
    Ho, fo, Hn, fn = ph.mats()
    lam = float(ph.lam[t])
    K, f = Hn + lam * (Ho - Hn), fn + lam * (fo - fn)
    M2 = sum(p * c.g2(mu, S) for p, c in ph.components(t) if p > 0)
    Km = K @ mu
    gg = K @ S @ K.T - np.outer(Km, f) - np.outer(f, Km) + np.outer(f, f)
    return (M2 - gg) / b


def moments(phases, theta0, b, v0=None, path=False):
    """Exact mean and covariance of theta_end under minibatch sampling noise (batch b, iid mixture sampling).
    Linear dynamics with state-quadratic noise covariance give a closed second-moment recursion on
    z = (theta, v):  m' = A m + c,  Z' = A Z A^T + A m c^T + c m^T A^T + c c^T + B N B^T,  B = (-eta I; I).
    Returns (mean_theta, cov_theta) [and the list of per-step (mean, cov) if path]."""
    th0 = np.asarray(theta0, float)
    d = th0.size
    m = np.concatenate([th0, np.zeros(d) if v0 is None else np.asarray(v0, float)])
    Z = np.outer(m, m)
    I = np.eye(d)
    hist = []
    for ph in phases:
        Ho, fo, Hn, fn = ph.mats()
        if ph.reset_v:
            m[d:] = 0
            Z[d:, :] = 0
            Z[:, d:] = 0
        for t in range(len(ph.lam)):
            lam, eta, be = ph.lam[t], ph.eta[t], ph.beta
            K, f = Hn + lam * (Ho - Hn), fn + lam * (fo - fn)
            N = grad_noise_cov(ph, t, m[:d], Z[:d, :d], b)
            A = np.block([[I - eta * K, -eta * be * I], [K, be * I]])
            c = np.concatenate([eta * f, -f])
            B = np.concatenate([-eta * I, I])
            Am = A @ m
            Z = A @ Z @ A.T + np.outer(Am, c) + np.outer(c, Am) + np.outer(c, c) + B @ N @ B.T
            m = Am + c
            if path:
                hist.append((m[:d].copy(), Z[:d, :d] - np.outer(m[:d], m[:d])))
    out = (m[:d], Z[:d, :d] - np.outer(m[:d], m[:d]))
    return out + (hist,) if path else out


def simulate_sampled(phases, theta0, b, n_paths, rng, v0=None):
    """Monte Carlo with literal minibatches: each of the b samples per step is drawn from old_j w.p.
    lam pi_j, else new; examples from population tasks (Gaussian) or uniformly from a Buffer. The update
    uses the minibatch-mean gradient mean_k x_k (x_k.theta - y_k). Returns theta_end (n_paths, d)."""
    d = np.asarray(theta0).size
    th = np.tile(np.asarray(theta0, float), (n_paths, 1))
    v = np.zeros_like(th) if v0 is None else np.tile(np.asarray(v0, float), (n_paths, 1))
    for ph in phases:
        if ph.reset_v:
            v[:] = 0
        for t in range(len(ph.lam)):
            comps = ph.components(t)
            cp = np.cumsum([p for p, _ in comps])
            which = np.minimum(np.searchsorted(cp, rng.random((n_paths, b)) * cp[-1], side='right'), len(comps) - 1)
            x = np.empty((n_paths, b, d))
            y = np.empty((n_paths, b))
            for j, (p, c) in enumerate(comps):
                mask = which == j
                n = int(mask.sum())
                if n:
                    xs, ys = c.sample(rng, (n,))
                    x[mask], y[mask] = xs, ys
            r = np.einsum('pbd,pd->pb', x, th) - y
            g = np.einsum('pb,pbd->pd', r, x) / b
            v = ph.beta * v + g
            th = th - ph.eta[t] * v
    return th


# ------------------------------------------------------------------ helpers
def rand_spd(rng, d, lo=.05, hi=2.0):
    """Random SPD matrix with eigenvalues log-uniform in [lo, hi] and a random eigenbasis."""
    V, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (V * np.exp(rng.uniform(np.log(lo), np.log(hi), d))) @ V.T


def commutator_norm(A, B):
    return np.linalg.norm(A @ B - B @ A)


def to_model1(H, a, b, theta0, v0=None):
    """Shared-Hessian reduction to model.py coordinates. Returns (hs, c, y0, u0, V, Delta_eig) for the
    eigen-directions with Delta_i != 0: y = (theta - b)_i/Delta_i, u = v_i/Delta_i, c_i = h_i Delta_i^2."""
    h, V = np.linalg.eigh(H)
    Dl = V.T @ (np.asarray(a) - np.asarray(b))
    keep = np.abs(Dl) > 0
    y0 = (V.T @ (np.asarray(theta0) - b))[keep] / Dl[keep]
    u0 = np.zeros(keep.sum()) if v0 is None else (V.T @ v0)[keep] / Dl[keep]
    return h[keep], h[keep] * Dl[keep] ** 2, y0, u0, V, Dl
