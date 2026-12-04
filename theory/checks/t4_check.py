"""Numerical check for T4 (flat amount with a finite buffer). See ../T4.md.

Run from theory/:   python3 checks/t4_check.py

Model (T4.md, section 1): x ~ N(0, h0 I_p); old task y = <a,x> + N(0, sigma^2);
new task population loss (h0/2)|theta - b|^2; buffer of m old examples (X, Y);
replay gradient = exact gradient of the buffer loss (1/2m)|X theta - Y|^2;
constant replay ratio lam; heavy ball beta = 0.9 with the cosine lr of model M
(0.01 -> 1e-4, R = 1200); theta_0 = a, v_0 = 0.
F = w L_old(theta_R) + (1 - w) L_new(theta_R), population losses.

Sections
  A  per-draw identity (Lemmas 1-2): p-dim simulation == eigen-coordinate closed form
  B  Theorem 1: E[F] and E[L_old] (Monte Carlo over buffers) == spectrum formula
  C  Wishart identities for the noise floor (Theorem 2(i))
  D  Theorem 3: marginal value formula, sign, threshold bracket (under EQ)
  E  Theorem 4: small-buffer threshold bound (Davidson-Szarek event)
  F  A*(m), flat level, gain, post-threshold slope vs m (EQ and finite-kappa)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import model as M  # noqa: E402

BETA = 0.9
R = 1200
ETA = M.cosine(R)  # 0.01 -> 1e-4
W = 0.8
rng = np.random.default_rng(20261118)


def rho(hs):
    """rho(h) = y_R of model M with lam = 0, y0 = 1, u0 = 0 (vectorized)."""
    hs = np.asarray(hs, float)
    return M.simulate_vec(np.zeros(R), ETA, hs.ravel(), np.ones(hs.size), BETA).reshape(hs.shape)


def q_of(lam, mu, h0, eq=False):
    """q = (1 - rho(h0 g)) / g, g = 1 - lam + lam mu; q := 0 where g = 0 (only multiplied by 0)."""
    g = 1 - lam + lam * mu
    if eq:
        return np.where(g > 0, 1 / np.where(g > 0, g, 1), 0.0)
    r = rho(h0 * g)
    return np.where(g > 0, (1 - r) / np.where(g > 0, g, 1), 0.0)


def EF_formula(lam, mu, h0, d, nu, w=W, eq=False):
    """Theorem 1, without the constant C: (h0 d / 2) sum_k [(1-w-(1-lam) q_k)^2 + nu lam^2 mu_k q_k^2]."""
    q = q_of(lam, mu, h0, eq)
    return 0.5 * h0 * d * np.sum((1 - w - (1 - lam) * q) ** 2 + nu * lam ** 2 * mu * q ** 2, axis=-1)


def Eold_formula(lam, mu, h0, d, nu, eq=False):
    """Theorem 2(i): E[L_old - sigma^2/2 | spectrum] = (h0 d/2) sum_k q_k^2 [(1-lam)^2 + nu lam^2 mu_k]."""
    q = q_of(lam, mu, h0, eq)
    return 0.5 * h0 * d * np.sum(q ** 2 * ((1 - lam) ** 2 + nu * lam ** 2 * mu), axis=-1)


def buffer_spectrum(Z):
    m = Z.shape[-2]
    mu = np.linalg.eigvalsh(np.swapaxes(Z, -1, -2) @ Z / m)
    return np.where(mu < 1e-10, 0.0, mu)


# ---------------------------------------------------------------- A, B
def simulate_full(lam, X, Y, a, b, h0):
    """Heavy ball in R^p with the actual buffer gradient; batched over draws. Returns theta_R."""
    N, m, p = X.shape
    Hb = np.swapaxes(X, 1, 2) @ X / m             # buffer Hessian
    cb = np.einsum('nmp,nm->np', X, Y) / m        # X^T Y / m
    th = np.broadcast_to(a, (N, p)).copy()
    v = np.zeros((N, p))
    for t in range(R):
        g = lam * (np.einsum('npq,nq->np', Hb, th) - cb) + (1 - lam) * h0 * (th - b)
        v = BETA * v + g
        th = th - ETA[t] * v
    return th


def losses(th, a, b, h0, sigma2):
    Lold = 0.5 * h0 * np.sum((th - a) ** 2, -1) + 0.5 * sigma2
    Lnew = 0.5 * h0 * np.sum((th - b) ** 2, -1)
    return Lold, Lnew


def draw(N, m, p, h0, sigma2):
    X = np.sqrt(h0) * rng.standard_normal((N, m, p))
    eps = np.sqrt(sigma2) * rng.standard_normal((N, m))
    return X, eps


def section_A(p, m, h0, sigma2, lam):
    a = rng.standard_normal(p)
    b = a - rng.standard_normal(p)
    X, eps = draw(3, m, p, h0, sigma2)
    Y = np.einsum('nmp,p->nm', X, a) + eps
    th = simulate_full(lam, X, Y, a, b, h0)
    Fs = W * losses(th, a, b, h0, sigma2)[0] + (1 - W) * losses(th, a, b, h0, sigma2)[1]
    out = []
    for n in range(3):
        Z = X[n] / np.sqrt(h0)
        mu, V = np.linalg.eigh(Z.T @ Z / m)
        mu = np.where(mu < 1e-10, 0.0, mu)
        delta = V.T @ (a - b)
        nvec = V.T @ (np.linalg.pinv(X[n]) @ eps[n])  # Lemma 1: a_hat - a = X^+ eps
        q = q_of(lam, mu, h0)
        e = q * (lam * mu * nvec - (1 - lam) * delta)  # Lemma 2
        Fc = 0.5 * h0 * np.sum((e + (1 - W) * delta) ** 2) + 0.5 * h0 * W * (1 - W) * delta @ delta \
            + 0.5 * W * sigma2
        out.append(abs(Fs[n] - Fc) / Fc)
    return max(out)


def section_B(p, m, h0, sigma2, lam, N):
    a = rng.standard_normal(p)
    b = a - rng.standard_normal(p) * 1.0
    D2 = np.sum((a - b) ** 2)
    d = D2 / p
    nu = sigma2 / (h0 * m * d)
    X, eps = draw(N, m, p, h0, sigma2)
    Y = np.einsum('nmp,p->nm', X, a) + eps
    th = simulate_full(lam, X, Y, a, b, h0)
    Lo, Ln = losses(th, a, b, h0, sigma2)
    Fs = W * Lo + (1 - W) * Ln
    mu = buffer_spectrum(X / np.sqrt(h0))
    C = 0.5 * W * (1 - W) * h0 * D2 + 0.5 * W * sigma2
    Ff = C + EF_formula(lam, mu, h0, d, nu)
    Of = 0.5 * sigma2 + Eold_formula(lam, mu, h0, d, nu)
    dF, dO = Fs - Ff, Lo - Of
    return (Fs.mean(), Ff.mean(), dF.mean(), dF.std(ddof=1) / np.sqrt(N),
            Lo.mean(), Of.mean(), dO.mean(), dO.std(ddof=1) / np.sqrt(N))


# ---------------------------------------------------------------- D
def dEF_eq(lam, mu, h0, d, nu, w=W):
    """Theorem 3: h0 d sum_{mu>0} mu (w + (1-w) mu + nu)(lam - lam*(mu)) / g^3."""
    g = 1 - lam + lam * mu
    ls = w / (w + (1 - w) * mu + nu)
    return h0 * d * np.sum(np.where(mu > 0, mu * (w + (1 - w) * mu + nu) * (lam - ls) / g ** 3, 0.0), -1)


def lam_star(mu, nu, w=W):
    return w / (w + (1 - w) * mu + nu)


def argmin_eq(mu, h0, d, nu):
    """A* for one spectrum under EQ: bisection on the derivative inside [0,1) (uniqueness of the root is checked numerically in D, not proved)."""
    lo, hi = 0.0, 1.0 - 1e-12
    if dEF_eq(lo, mu, h0, d, nu) >= 0:
        return 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if dEF_eq(mid, mu, h0, d, nu) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== A. per-draw identity: p-dim heavy ball vs closed form (Lemmas 1-2) ==")
    for (p, m, h0, s2) in [(30, 10, 1.0, 5.0), (30, 90, 1.0, 5.0), (30, 10, 0.05, 0.25), (30, 90, 0.05, 0.25)]:
        for lam in (0.0, 0.3, 0.8, 1.0):
            err = section_A(p, m, h0, s2, lam)
            print(f"  p={p} m={m:3d} h0={h0:<5} lam={lam:.1f}  max rel err = {err:.2e}")

    errs = [abs(M.G(ETA, h, BETA).sum() - (1 - float(rho(np.array([h]))[0]))) for h in (0.01, 0.05, 0.3, 1.0, 9.0)]
    print(f"  kernel link: max_h |sum_s G_h(s) - (1 - rho(h))| = {max(errs):.2e}  (h in 0.01..9)")

    print("\n== B. Theorem 1 / 2(i): Monte Carlo over buffers (N=2000), paired differences ==")
    for (p, m, h0, s2) in [(30, 10, 1.0, 5.0), (30, 90, 1.0, 5.0), (30, 10, 0.05, 0.25), (30, 90, 0.05, 0.25)]:
        for lam in (0.3, 0.8):
            Fs, Ff, dF, seF, Lo, Of, dO, seO = section_B(p, m, h0, s2, lam, 2000)
            print(f"  p={p} m={m:3d} h0={h0:<5} lam={lam}: E F sim {Fs:.5f} formula {Ff:.5f} "
                  f"diff {dF:+.2e} (SE {seF:.1e}, z={dF / seF:+.2f}) | E L_old sim {Lo:.5f} "
                  f"formula {Of:.5f} diff {dO:+.2e} (SE {seO:.1e}, z={dO / seO:+.2f})")

    print("\n== C. Wishart identities: E tr(G^+) (G = Z^T Z / m) ==")
    for (p, m) in [(20, 60), (20, 30), (60, 20), (60, 40)]:
        N = 20000
        Z = rng.standard_normal((N, m, p))
        mu = buffer_spectrum(Z)
        tr = np.sum(np.where(mu > 0, 1 / np.where(mu > 0, mu, 1), 0), -1)
        exact = m * p / (m - p - 1) if m > p + 1 else m * m / (p - m - 1)
        print(f"  p={p} m={m}: MC {tr.mean():.4f} +- {tr.std(ddof=1) / np.sqrt(N):.4f}   exact {exact:.4f}")

    print("\n== D. Theorem 3 (EQ): derivative formula, sign, bracket ==")
    p, h0, d = 40, 1.0, 1.0
    worst_fd, bracket_ok, sign_ok, n = 0.0, 0, 0, 0
    for m in (5, 10, 20, 40, 80, 400):
        for _ in range(50):
            mu = buffer_spectrum(rng.standard_normal((m, p)))
            nu = rng.uniform(0, 2)
            for lam in rng.uniform(0.01, 0.98, 5):
                hstep = 1e-6
                fd = (EF_formula(lam + hstep, mu, h0, d, nu, eq=True)
                      - EF_formula(lam - hstep, mu, h0, d, nu, eq=True)) / (2 * hstep)
                an = dEF_eq(lam, mu, h0, d, nu)
                worst_fd = max(worst_fd, abs(fd - an) / max(1.0, abs(an)))
            pos = mu[mu > 0]
            lo_b, hi_b = lam_star(pos.max(), nu), lam_star(pos.min(), nu)
            A = argmin_eq(mu, h0, d, nu)
            bracket_ok += (lo_b - 1e-9 <= A <= hi_b + 1e-9)
            grid = np.linspace(0.001, 0.999, 400)
            der = np.array([dEF_eq(x, mu, h0, d, nu) for x in grid])
            sign_ok += np.all(der[grid < lo_b] < 0) and np.all(der[grid > hi_b] > 0) \
                and np.all(np.diff(np.sign(der)) >= 0)
            n += 1
    print(f"  max |finite diff - formula| (rel) = {worst_fd:.2e} over {n * 5} points")
    print(f"  A* inside [lam*(mu_max), lam*(mu_min+)]: {bracket_ok}/{n};  "
          f"derivative <0 below, >0 above bracket, single sign change: {sign_ok}/{n}")

    print("\n== E. Theorem 4: P(mu_min+ >= (sqrt(p/m) - 1 - t/sqrt(m))^2) vs 1 - 2 exp(-t^2/2) ==")
    for (p, m, t) in [(200, 10, 2.5), (200, 20, 3.0), (400, 10, 3.0), (400, 40, 3.0)]:
        N = 2000
        Z = rng.standard_normal((N, m, p))
        s = np.linalg.svd(Z, compute_uv=False)
        mumin = s[:, -1] ** 2 / m
        thr = max(np.sqrt(p / m) - 1 - t / np.sqrt(m), 0) ** 2
        print(f"  p={p} m={m} t={t}: freq {np.mean(mumin >= thr):.4f}  guaranteed >= "
              f"{1 - 2 * np.exp(-t * t / 2):.4f}; bound mu_min+ >= {thr:.3f}, mean mu_min+ {mumin.mean():.3f}; "
              f"=> A* <= {lam_star(thr, 0.0):.3f} (nu=0)")

    print("\n== F. Amount curve vs buffer size m (p=100, w=0.8, sigma^2/(h0 d)=5, 40 buffers each) ==")
    p, d = 100, 1.0
    grid = np.linspace(0.0, 0.99, 100)
    for h0 in (1.0, 0.05):
        kappa0 = h0 * ETA[0] * R / (1 - BETA)
        eq_flags = (True, False) if h0 == 1.0 else (False,)
        for eq in eq_flags:
            tag = "EQ (q = 1/g)" if eq else f"finite kappa0 = h0 eta0 R/(1-beta) = {kappa0:.0f}"
            print(f"  -- h0={h0}, {tag}")
            print("     m    nu    A*     [bracket mean]    F(0)-Fmin  F(0.99)-Fmin  slope(A*->A*+0.2)  Fmin-C")
            for m in (10, 20, 50, 100, 200, 500, 2000):
                nu = 5.0 / m
                curves, brk = [], []
                for _ in range(40):
                    mu = buffer_spectrum(rng.standard_normal((m, p)))
                    pos = mu[mu > 0]
                    brk.append((lam_star(pos.max(), nu), lam_star(pos.min(), nu)))
                    if eq:
                        curves.append([EF_formula(x, mu, h0, d, nu, eq=True) for x in grid])
                    else:
                        lamg = grid[:, None]
                        curves.append(EF_formula(lamg, mu[None, :], h0, d, nu))
                c = np.mean(curves, 0)
                i = int(np.argmin(c))
                j = min(i + 20, len(grid) - 1)
                bl, bh = np.mean(brk, 0)
                print(f"   {m:4d} {nu:5.3f}  {grid[i]:.2f}   [{bl:.3f}, {bh:.3f}]   {c[0] - c[i]:8.3f}  "
                      f"{c[-1] - c[i]:10.3f}   {(c[j] - c[i]) / (grid[j] - grid[i] + 1e-12):12.3f}   {c[i]:8.3f}")

    print("\n== F2. floor bound (Theorem 2(ii)) vs achieved min, EQ, p=100 ==")
    for m in (10, 50, 200, 1000):
        nu = 5.0 / m
        fl, ach, jen = [], [], []
        for _ in range(40):
            mu = buffer_spectrum(rng.standard_normal((m, p)))
            pos = mu[mu > 0]
            fl.append(0.5 * d * W ** 2 * ((p - pos.size) + np.sum(nu / (pos + nu))))
            ach.append(min(EF_formula(x, mu, 1.0, d, nu, eq=True) for x in grid))
            mbar = pos.mean()
            jen.append(0.5 * d * W ** 2 * ((p - pos.size) + pos.size * nu / (mbar + nu)))
        print(f"  m={m:5d}: Jensen bound {np.mean(jen):.3f} <= floor {np.mean(fl):.3f} <= min_lam E[F|mu]-C "
              f"{np.mean(ach):.3f};  F(0)-C = {0.5 * d * W ** 2 * p:.1f}")
    section_F3()
    section_G()


def section_F3():
    print("\n== F3. (EQ) vs finite kappa on lam in [0, 0.9] (p=100, w=0.8, sigma^2/(h0 d)=5, 40 buffers) ==")
    print("  rho(h) (heavy ball, cosine 0.01->1e-4, R=1200):",
          {h: round(float(rho(np.array([h]))[0]), 4) for h in (0.02, 0.05, 0.08, 0.1, 0.2, 0.5)})
    p, d = 100, 1.0
    grid = np.linspace(0.0, 0.9, 91)
    for m in (10, 20, 50, 200):
        nu = 5.0 / m
        mus = [buffer_spectrum(rng.standard_normal((m, p))) for _ in range(40)]
        row = []
        for h0, eq in ((1.0, True), (1.0, False), (0.05, False)):
            c = np.mean([EF_formula(grid[:, None], mu[None, :], h0, d, nu, eq=eq) for mu in mus], 0)
            i = int(np.argmin(c))
            row.append(f"{'EQ' if eq else 'kappa0=%g' % (h0 * ETA[0] * R / (1 - BETA))}: A*={grid[i]:.2f} "
                       f"rise A*->0.9 = {(c[-1] - c[i]) / (c[0] - c[i] + 1e-300):.3f} of gain")
        print(f"  m={m:4d}  " + " | ".join(row))


def section_G():
    print("\n== G. marginal value -dE[F]/dlam at lam=0.1 vs 0.5 (EQ, p=100, sigma^2/(h0 d)=5, 40 buffers) ==")
    p, d = 100, 1.0
    for m in (10, 20, 50, 200, 2000):
        nu = 5.0 / m
        mus = [buffer_spectrum(rng.standard_normal((m, p))) for _ in range(40)]
        v1 = -np.mean([dEF_eq(0.1, mu, 1.0, d, nu) for mu in mus])
        v5 = -np.mean([dEF_eq(0.5, mu, 1.0, d, nu) for mu in mus])
        print(f"  m={m:4d}: marginal value at 0.1 = {v1:8.3f}, at 0.5 = {v5:8.3f}, ratio {v5 / v1:+.3f}")


if __name__ == "__main__":
    main()
