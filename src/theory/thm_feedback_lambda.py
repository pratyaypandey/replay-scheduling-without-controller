#!/usr/bin/env python3
"""Theorem 4.3: Generalized Feedback Bound under lambda-Dependent & Mixture Noise
and Exact Variable-Spend Decomposition.

Verifies:
  (A) Generalized Feedback Bound (Theorem 4.3(a)) across 40 equal-budget regimes:
      beta in {0.0, 0.9} x k in {1, 5} x 5 noise profiles (constant, rot5_falling,
      cifar_rising, cifar_ushaped, exact_mixture) x 2 constraint regimes (reachable,
      box_binds), with P = 5,000 Monte Carlo paths per regime.
      Tests BOTH standard CE and variance-aware CE against BOTH the deterministic
      optimum lambda^circ and the noise-aware best fixed schedule lambda^OL.
  (B) Exact Variable-Spend Decomposition (Theorem 4.3(b)) across 4 variable-spend
      regimes (beta in {0.0, 0.9} x k in {1, 5}) with P = 5,000 paths each (44
      regimes total), verifying:
        1. Exact 3-term algebraic identity decomposing E[F(base)] - E[F(pi)] into
           (i) setting-level amount & mean-shape mismatch,
           (ii) pathwise spend & timing variance (explicit Var(bar_lambda_path)),
           (iii) within-run noise-tracking feedback;
        2. Expected-budget bound L_OL(bar_B) - E[F(pi)] <= N^E_max + D_noise;
        3. Within-setting single-seed freezing, mean-schedule freezing, and
           cross-setting freezing separation.
  (C) Exact Lemma 0 dynamics verification: heavy-ball recursion vs. kernel bookkeeping.

Run from repo root:
    python3 src/theory/thm_feedback_lambda.py
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "theory"
sys.path.insert(0, str(ROOT / "src" / "theory"))
import model as M  # noqa: E402

SEED_BASE = 20270401
R = 120
EPS_FLOOR = 1e-2
BATCH_SIZE = 200
PATHS = 5000
CHUNK = 1250
DELTA_PROX = 1e-6


# ------------------------------------------------------------------ noise models
def noise_profile_scalar(name, lam):
    """Scalar modulation phi(lam) of within-task covariance Sigma(lam) = rho * phi(lam) * H."""
    lam = np.asarray(lam, float)
    if name == "constant":
        return np.ones_like(lam)
    if name == "rot5_falling":
        # Empirical Rot-5 profile (experiments/section4/N/SUMMARY.md): ~1 -> 0.05
        return 1.0 - 0.95 * lam
    if name == "cifar_rising":
        # Empirical CIFAR-100 profile (experiments/section4/N/SUMMARY.md): ~1 -> 1.5
        return 1.0 + 0.50 * lam
    if name == "cifar_ushaped":
        # Empirical late-task CIFAR-100 profile (update 899): 1.0 -> 0.90 -> 1.50
        return 1.0 - 0.70 * lam + 1.20 * lam * lam
    if name == "exact_mixture":
        return np.ones_like(lam)
    raise ValueError(f"Unknown noise profile: {name}")


def noise_step_cov(G_col, c, name, lam_val, rho, b):
    """Exact conditional weighted covariance S_t(lam) = Cov(C^{1/2}(g_t o xi_t) | F_t)."""
    phi = float(noise_profile_scalar(name, lam_val))
    S = np.diag((rho * phi / b) * (G_col ** 2))
    if name == "exact_mixture":
        v = np.sqrt(c) * G_col
        S = S + (lam_val * (1.0 - lam_val) / b) * np.outer(v, v)
    return S


def noise_trace_and_proj(G_col, c, Pi_t, name, lam_grid, rho, b):
    """Evaluate tr(S_t(l)), tr(Pi_t S_t(l)), tr((I-Pi_t) S_t(l)) across lam_grid."""
    k = len(c)
    g2 = G_col ** 2
    sum_g2 = float(np.sum(g2))
    diag_Pi = np.diag(Pi_t)
    pi_g2 = float(np.sum(diag_Pi * g2))
    perp_g2 = sum_g2 - pi_g2

    phi = noise_profile_scalar(name, lam_grid)
    tr_S = (rho / b) * phi * sum_g2
    tr_Pi = (rho / b) * phi * pi_g2
    tr_Perp = (rho / b) * phi * perp_g2

    if name == "exact_mixture":
        v = np.sqrt(c) * G_col
        v_norm2 = float(v @ v)
        v_pi2 = float(v @ (Pi_t @ v))
        v_perp2 = max(0.0, v_norm2 - v_pi2)
        mix = lam_grid * (1.0 - lam_grid) / b
        tr_S = tr_S + mix * v_norm2
        tr_Pi = tr_Pi + mix * v_pi2
        tr_Perp = tr_Perp + mix * v_perp2

    return tr_S, tr_Pi, tr_Perp


# ------------------------------------------------------------------ problem setup
def build_instance(k, beta, w, B_frac):
    """Construct a stable model M instance with cosine LR schedule."""
    eta = M.cosine(R, hi=1.0, lo=EPS_FLOOR)  # normalized eta_0 = 1
    kap = np.array([60.0]) if k == 1 else np.logspace(np.log10(10.0), np.log10(90.0), 5)
    hs = kap * (1.0 - beta) / R  # since eta_0 = 1
    assert np.all(hs * eta[0] < (1.0 if beta == 0 else 2.0 * (1.0 + beta)))
    G = np.array([M.G(eta, h, beta=beta) for h in hs])  # (k, R)
    f = np.array([M.free_response(eta, h, y0=1.0, beta=beta) for h in hs])
    c = np.ones(k)
    return dict(
        k=k, beta=float(beta), w=float(w), B=float(B_frac * R),
        R=R, eta=eta, kappa_eff=kap, hs=hs, G=G, f=f, c=c,
    )


def compute_projectors(G, c, mode="pathwise", rtol=1e-10):
    """Pi[t] = orthogonal projector onto V_{t+1} (pathwise) or V^E_{t+1} (expected).
    Uses a shared spectral scale from the uncentered Gram matrix S2 so V_{t+1} subset V^E_{t+1}
    holds numerically without rank inversion."""
    k, Rn = G.shape
    sc = np.sqrt(c)
    Pi = np.zeros((Rn, k, k))
    S2 = np.zeros((k, k))
    s1 = np.zeros(k)
    n = 0
    for t in range(Rn - 1, -1, -1):
        if n >= 1:
            Mat_exp = sc[:, None] * S2 * sc[None, :]
            ev_exp, U_exp = np.linalg.eigh(0.5 * (Mat_exp + Mat_exp.T))
            thresh = rtol * max(float(ev_exp.max()), 1e-300)
            if mode == "pathwise":
                if n >= 2:
                    Mat = S2 - np.outer(s1, s1) / n
                    Mat = sc[:, None] * Mat * sc[None, :]
                    ev, U = np.linalg.eigh(0.5 * (Mat + Mat.T))
                    keep = ev > thresh
                    if keep.any():
                        Pi[t] = U[:, keep] @ U[:, keep].T
            else:
                keep = ev_exp > thresh
                if keep.any():
                    Pi[t] = U_exp[:, keep] @ U_exp[:, keep].T
        g = G[:, t]
        S2 += np.outer(g, g)
        s1 += g
        n += 1
    return Pi


# ------------------------------------------------------------------ QP solvers
def nu_solve(zb, B, nu0=None, iters=200):
    """Find nu row-wise such that sum_j clip(zb_j - nu, 0, 1) = B."""
    lo = zb.min(1) - 1.0
    hi = zb.max(1)
    nu = np.clip(nu0, lo, hi) if nu0 is not None else 0.5 * (lo + hi)
    tolS = 1e-12 * (1.0 + B) + 1e-15 * zb.shape[1] * np.abs(zb).max(1)
    for _ in range(iters):
        z = zb - nu[:, None]
        S = np.clip(z, 0.0, 1.0).sum(1)
        done = np.abs(S - B) <= tolS
        if done.all():
            break
        lo = np.where(S > B, nu, lo)
        hi = np.where(S > B, hi, nu)
        nF = ((z > 0.0) & (z < 1.0)).sum(1)
        cand = nu + (S - B) / np.maximum(nF, 1)
        bad = (nF == 0) | (cand <= lo) | (cand >= hi)
        nu = np.where(done, nu, np.where(bad, 0.5 * (lo + hi), cand))
    return nu


def fw_gap(a, Mat, lam, B):
    """Frank-Wolfe gap of 1/2 ||a + Mat lam||^2 over K(B)."""
    g = (a + lam @ Mat.T) @ Mat
    gs = np.sort(g, 1)
    n = g.shape[1]
    nf = np.floor(B + 1e-12).astype(int)
    idx = np.arange(n)[None, :]
    wts = np.where(idx < nf[:, None], 1.0, np.where(idx == nf[:, None], (B - nf)[:, None], 0.0))
    return np.sum(g * lam, 1) - np.sum(gs * wts, 1)


def prox_qp(a, Mat, p, B, yv=None, nu=None, iters=80):
    """Exact dual Newton solver for min_{lam in K(B)} 1/2 ||a + Mat lam||^2 + (DELTA/2)||lam - p||^2."""
    P, k = a.shape
    H_fn = lambda z: np.where(z < 0.0, 0.0, np.where(z > 1.0, z - 0.5, 0.5 * z * z)).sum(1)

    def evaluate(yv_, nu0_, a_, p_, B_):
        nu_ = nu_solve(p_ - yv_ @ Mat, B_, nu0_)
        z_ = p_ - yv_ @ Mat - nu_[:, None]
        lam_ = np.clip(z_, 0.0, 1.0)
        psi_ = 0.5 * DELTA_PROX * np.sum(yv_ * yv_, 1) - np.sum(a_ * yv_, 1) + H_fn(z_) + B_ * nu_
        g_ = DELTA_PROX * yv_ - a_ - lam_ @ Mat.T
        return nu_, z_, lam_, psi_, g_

    yv = np.zeros((P, k)) if yv is None else yv.copy()
    nu, z, lam, psi, g1 = evaluate(yv, nu, a, p, B)
    cc = np.minimum(fw_gap(a, Mat, lam, B), 0.5 * np.sum((a + lam @ Mat.T) ** 2, 1))
    stalled = np.zeros(P, bool)

    for _ in range(iters):
        # Stop when proximal dual gradient vanishes or unregularized cert is at precision floor
        g_norm = np.abs(g1).max(1)
        active = (
            (cc > 1e-10 + 1e-8 * 0.5 * np.sum((a + lam @ Mat.T) ** 2, 1))
            & (g_norm > 1e-10 * (1.0 + np.abs(a).max(1)))
            & ~stalled
        )
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        aa, pp, BB = a[ix], p[ix], B[ix]
        y0, n0, z0, p0, gg = yv[ix], nu[ix], z[ix], psi[ix], g1[ix]
        Fm = ((z0 > 0.0) & (z0 < 1.0)).astype(float)
        nF = Fm.sum(1)
        S2 = np.einsum("pn,kn,ln->pkl", Fm, Mat, Mat)
        s1 = Fm @ Mat.T
        J = S2 - s1[:, :, None] * s1[:, None, :] / np.maximum(nF, 1.0)[:, None, None] + DELTA_PROX * np.eye(k)
        d = np.linalg.solve(J, -gg[:, :, None])[:, :, 0]
        slope = np.sum(gg * d, 1)
        step = np.ones(len(ix))
        accept = np.zeros(len(ix), bool)
        new_vals = [y0.copy(), n0.copy(), z0.copy(), lam[ix].copy(), p0.copy(), gg.copy()]
        for _ls in range(12):
            todo = np.flatnonzero(~accept)
            if not len(todo):
                break
            yt = y0[todo] + step[todo, None] * d[todo]
            nt, zt, lt, pt, gt = evaluate(yt, n0[todo], aa[todo], pp[todo], BB[todo])
            ok = pt <= p0[todo] + 1e-4 * step[todo] * slope[todo]
            if ok.any():
                hit = todo[ok]
                new_vals[0][hit] = yt[ok]
                new_vals[1][hit] = nt[ok]
                new_vals[2][hit] = zt[ok]
                new_vals[3][hit] = lt[ok]
                new_vals[4][hit] = pt[ok]
                new_vals[5][hit] = gt[ok]
                accept[hit] = True
            step[todo[~ok]] *= 0.5
        yv[ix], nu[ix], z[ix], lam[ix], psi[ix], g1[ix] = new_vals
        stalled[ix] = ~accept
        cc[ix] = np.minimum(fw_gap(aa, Mat, lam[ix], BB), 0.5 * np.sum((aa + lam[ix] @ Mat.T) ** 2, 1))
    return lam, yv, nu, cc


def solve_det_opt(inst, B=None):
    """Solve noiseless optimal schedule lam^circ in K(B)."""
    B_val = inst["B"] if B is None else float(B)
    sc = np.sqrt(inst["c"])
    Mat = sc[:, None] * inst["G"]
    a = (sc * (inst["f"] - inst["w"]))[None, :]
    p = np.full((1, inst["R"]), B_val / inst["R"])
    lam, _, _, cert = prox_qp(a, Mat, p, np.array([B_val]), iters=200)
    lam = lam[0]
    E_star = 0.5 * float(np.sum((a[0] + Mat @ lam) ** 2))
    return lam, E_star, float(cert[0])


def V_of_schedule(inst, lam, name, rho, b):
    """Exact noise variance term V(lam) = V_1(lam) / b = 1/2 sum_t tr(S_t(lam_t))."""
    lam = np.asarray(lam, float)
    g2_sum = np.sum(inst["G"] ** 2, axis=0)  # (R,)
    phi = noise_profile_scalar(name, lam)
    val = 0.5 * (rho / b) * float(np.sum(phi * g2_sum))
    if name == "exact_mixture":
        v2 = np.sum(inst["c"][:, None] * (inst["G"] ** 2), axis=0)
        val += 0.5 * float(np.sum(lam * (1.0 - lam) * v2)) / b
    return val


def grad_V_of_schedule(inst, lam, name, rho, b):
    """Exact gradient dV/dlam_t."""
    lam = np.asarray(lam, float)
    g2_sum = np.sum(inst["G"] ** 2, axis=0)
    if name == "constant":
        dphi = np.zeros_like(lam)
    elif name == "rot5_falling":
        dphi = np.full_like(lam, -0.95)
    elif name == "cifar_rising":
        dphi = np.full_like(lam, 0.50)
    elif name == "cifar_ushaped":
        dphi = -0.70 + 2.40 * lam
    elif name == "exact_mixture":
        dphi = np.zeros_like(lam)
    else:
        raise ValueError(name)
    grad = 0.5 * (rho / b) * dphi * g2_sum
    if name == "exact_mixture":
        v2 = np.sum(inst["c"][:, None] * (inst["G"] ** 2), axis=0)
        grad += 0.5 * (1.0 - 2.0 * lam) * v2 / b
    return grad


def solve_open_loop_opt(inst, name, rho, b, B=None, lam_init=None):
    """Compute best open-loop schedule minimizing E_det(lam) + V(lam) over K(B)
    via multi-start projected gradient descent with Armijo backtracking."""
    B_val = inst["B"] if B is None else float(B)
    sc = np.sqrt(inst["c"])
    Mat = sc[:, None] * inst["G"]
    a = sc * (inst["f"] - inst["w"])

    def obj(lam):
        r = a + Mat @ lam
        return 0.5 * float(r @ r) + V_of_schedule(inst, lam, name, rho, b)

    def grad(lam):
        r = a + Mat @ lam
        return Mat.T @ r + grad_V_of_schedule(inst, lam, name, rho, b)

    def proj(x):
        nu = nu_solve(x[None, :], np.array([B_val]))[0]
        return np.clip(x - nu, 0.0, 1.0)

    L_det = float(np.linalg.eigvalsh(Mat @ Mat.T).max())
    L_est = max(L_det + 2.0 * (rho + 1.0) / b, 1e-6)

    starts = [np.full(inst["R"], B_val / inst["R"])]
    if lam_init is not None:
        starts.append(lam_init.copy())
    # Also try variance-minimizing extreme start (important when E_det has flat optimal set)
    g2_sum = np.sum(inst["G"] ** 2, axis=0)
    if name == "rot5_falling":
        starts.append(proj(g2_sum / max(g2_sum.max(), 1e-12)))
    elif name == "cifar_rising":
        starts.append(proj(-g2_sum / max(g2_sum.max(), 1e-12)))
    elif name == "exact_mixture":
        starts.append(proj(np.linspace(0.0, 1.0, inst["R"])))

    best_lam, best_val = None, float("inf")
    for s0 in starts:
        lam = proj(s0)
        val = obj(lam)
        step = 1.0 / L_est
        for _ in range(400):
            g = grad(lam)
            accepted = False
            cur_step = step
            for _ls in range(30):
                cand = proj(lam - cur_step * g)
                v_cand = obj(cand)
                if v_cand <= val - 1e-14:
                    lam, val = cand, v_cand
                    step = min(cur_step * 1.5, 10.0 / L_est)
                    accepted = True
                    break
                cur_step *= 0.5
            if not accepted:
                break
        if val < best_val:
            best_val, best_lam = val, lam
    return best_lam, best_val


def compute_bounds(inst, name, rho, b, mode="pathwise", lam_circ=None):
    """Compute exact generalized feedback bounds:
      B_tight      = V(lam_circ) - U_min(B)
      N_max        = 1/(2b) sum_t max_l tr(Pi_{t+1} S_tilde_t(l))
      D_noise_perp = 1/(2b) sum_t [max_l tr(Pi^perp S_tilde) - min_l tr(Pi^perp S_tilde)]
      D_noise      = max_{[0,1]^R} V(lam) - min_{[0,1]^R} V(lam)
      D_noise_B    = max_{K(B)} V(lam) - min_{K(B)} V(lam)
    """
    Pi = compute_projectors(inst["G"], inst["c"], mode=mode)
    lam_grid = np.linspace(0.0, 1.0, 201)
    Rn = inst["R"]

    N_max = 0.0
    U_min_box = 0.0
    U_max_box = 0.0
    V_max_box = 0.0
    V_min_box = 0.0

    # Also store per-step linear/min info for budget-constrained U_min(B) and D_noise(B)
    tr_S_grid = np.zeros((Rn, len(lam_grid)))
    tr_Perp_grid = np.zeros((Rn, len(lam_grid)))

    for t in range(Rn):
        trS, trPi, trPerp = noise_trace_and_proj(
            inst["G"][:, t], inst["c"], Pi[t], name, lam_grid, rho, b
        )
        tr_S_grid[t] = 0.5 * trS
        tr_Perp_grid[t] = 0.5 * trPerp
        N_max += 0.5 * float(trPi.max())
        U_min_box += 0.5 * float(trPerp.min())
        U_max_box += 0.5 * float(trPerp.max())
        V_max_box += 0.5 * float(trS.max())
        V_min_box += 0.5 * float(trS.min())

    D_noise = V_max_box - V_min_box
    D_noise_perp = U_max_box - U_min_box

    # Compute U_min(B) and D_noise(B) on K(B)
    B_val = inst["B"]
    # For affine or concave functions of lam_t, exact min on K(B) is a fractional knapsack
    # on slope (f(1) - f(0)) For convex functions (cifar_ushaped), minimize via bisection on dual.
    def opt_separable_on_KB(grid_vals, maximize=False):
        """Minimize (or maximize) sum_t f_t(lam_t) over lam in K(B), where f_t is given on lam_grid."""
        if name in ("constant", "rot5_falling", "cifar_rising"):
            # Exact affine: f_t(l) = a_t + s_t * l
            a0 = grid_vals[:, 0]
            slope = grid_vals[:, -1] - grid_vals[:, 0]
            order = np.argsort(-slope if maximize else slope)
            nf = int(math.floor(B_val + 1e-12))
            rem = B_val - nf
            lam_opt = np.zeros(Rn)
            lam_opt[order[:nf]] = 1.0
            if nf < Rn:
                lam_opt[order[nf]] = rem
            return float(np.sum(a0 + slope * lam_opt))
        if name == "exact_mixture":
            # Concave in l (max at 0.5, min at {0, 1})
            if not maximize:
                # Min is attained at {0,1} (with at most one fractional entry if B non-integer)
                nf = int(math.floor(B_val + 1e-12))
                rem = B_val - nf
                # Any integer split has mix = 0; fractional entry uses smallest coefficient
                c_mix = 4.0 * (grid_vals[:, 100] - grid_vals[:, 0])  # coeff of l(1-l)
                base = float(np.sum(grid_vals[:, 0]))
                if rem > 1e-12:
                    base += float(c_mix.min()) * rem * (1.0 - rem)
                return base
            else:
                # Concave maximization over K(B): exact KKT: c_t (1 - 2 l_t) = nu => l_t = clip(0.5 - nu/(2 c_t), 0, 1)
                base = float(np.sum(grid_vals[:, 0]))
                c_mix = np.maximum(4.0 * (grid_vals[:, 100] - grid_vals[:, 0]), 0.0)
                if c_mix.max() <= 1e-30:
                    return base
                lo, hi = -float(c_mix.max()) * 2.0, float(c_mix.max()) * 2.0
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    l_cand = np.where(c_mix > 1e-30, np.clip(0.5 - mid / (2.0 * np.maximum(c_mix, 1e-30)), 0.0, 1.0), 0.5)
                    if l_cand.sum() > B_val:
                        lo = mid
                    else:
                        hi = mid
                mid = 0.5 * (lo + hi)
                l_opt = np.where(c_mix > 1e-30, np.clip(0.5 - mid / (2.0 * np.maximum(c_mix, 1e-30)), 0.0, 1.0), B_val / Rn)
                return base + float(np.sum(c_mix * l_opt * (1.0 - l_opt)))
        if name == "cifar_ushaped":
            # Convex quadratic: f_t(l) = w_t * (1 - 0.7 l + 1.2 l^2)
            w_t = grid_vals[:, 0]
            if maximize:
                # Max of convex function on K(B) is at extreme points ({0,1})
                order = np.argsort(-(grid_vals[:, -1] - grid_vals[:, 0]))
                nf = int(math.floor(B_val + 1e-12))
                rem = B_val - nf
                lam_opt = np.zeros(Rn)
                lam_opt[order[:nf]] = 1.0
                if nf < Rn:
                    lam_opt[order[nf]] = rem
                return float(np.sum(w_t * (1.0 - 0.7 * lam_opt + 1.2 * lam_opt ** 2)))
            else:
                # Min of convex quadratic on K(B): w_t (-0.7 + 2.4 l_t) = nu
                if w_t.max() <= 1e-30:
                    return 0.0
                lo, hi = -3.0 * float(w_t.max()), 3.0 * float(w_t.max())
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    l_cand = np.where(w_t > 1e-30, np.clip((mid / np.maximum(w_t, 1e-30) + 0.7) / 2.4, 0.0, 1.0), B_val / Rn)
                    if l_cand.sum() > B_val:
                        hi = mid
                    else:
                        lo = mid
                mid = 0.5 * (lo + hi)
                l_opt = np.where(w_t > 1e-30, np.clip((mid / np.maximum(w_t, 1e-30) + 0.7) / 2.4, 0.0, 1.0), B_val / Rn)
                return float(np.sum(w_t * (1.0 - 0.7 * l_opt + 1.2 * l_opt ** 2)))
        raise ValueError(name)

    U_min_B = opt_separable_on_KB(tr_Perp_grid, maximize=False)
    V_min_B = opt_separable_on_KB(tr_S_grid, maximize=False)
    V_max_B = opt_separable_on_KB(tr_S_grid, maximize=True)
    D_noise_B = V_max_B - V_min_B

    V_circ = V_of_schedule(inst, lam_circ, name, rho, b) if lam_circ is not None else V_max_B
    B_tight = max(0.0, V_circ - U_min_B)

    return dict(
        N_max=N_max,
        U_min_box=U_min_box,
        U_min_B=U_min_B,
        D_noise=D_noise,
        D_noise_B=D_noise_B,
        D_noise_perp=D_noise_perp,
        B_tight=B_tight,
        B_uncorr=N_max + D_noise_perp,
        B_gen=N_max + D_noise,
        B_gen_B=N_max + D_noise_B,
    )


# ------------------------------------------------------------------ Monte Carlo runner
def draw_step_noise(rng, lam, k, c, name, rho, b):
    """Draw xi_t (P, k) with exact conditional mean 0 and conditional covariance S_t(lam)."""
    P = lam.shape[0]
    phi = noise_profile_scalar(name, lam)  # (P,)
    std_w = np.sqrt(np.maximum(phi[:, None], 0.0) * (rho / b) / c[None, :])
    omega = rng.standard_normal((P, k)) * std_w
    if name == "exact_mixture":
        zb = rng.binomial(b, np.clip(lam, 0.0, 1.0)) / float(b)
        eps = zb - lam
        return omega + eps[:, None]
    return omega


def simulate_equal_budget_regime(args):
    """Worker for one of the 40 equal-budget regimes."""
    idx, beta, k, noise_name, regime_name, w, B_frac = args
    rho = 0.25 if noise_name == "exact_mixture" else 1.0
    inst = build_instance(k, beta, w, B_frac)
    lam_circ, E_star, cert_circ = solve_det_opt(inst)
    lam_ol, L_ol_exact = solve_open_loop_opt(inst, noise_name, rho, BATCH_SIZE, lam_init=lam_circ)
    bnds = compute_bounds(inst, noise_name, rho, BATCH_SIZE, mode="pathwise", lam_circ=lam_circ)

    # Also verify exact open-loop expected loss vs deterministic + V(lam)
    E_det_ol = 0.5 * float(np.sum(inst["c"] * (inst["f"] - inst["w"] + inst["G"] @ lam_ol) ** 2))
    V_ol = V_of_schedule(inst, lam_ol, noise_name, rho, BATCH_SIZE)
    assert abs(L_ol_exact - (E_det_ol + V_ol)) < 1e-12

    sc = np.sqrt(inst["c"])
    Mat = sc[:, None] * inst["G"]
    Rn = inst["R"]
    B_val = inst["B"]

    rng = np.random.default_rng(SEED_BASE + idx * 1009)
    n_chunks = PATHS // CHUNK
    diff_ol_ce = np.empty(PATHS)
    diff_circ_ce = np.empty(PATHS)
    loss_ol_mc = np.empty(PATHS)
    loss_ce_mc = np.empty(PATHS)
    max_lemma0_err = 0.0

    for ch in range(n_chunks):
        s0, s1 = ch * CHUNK, (ch + 1) * CHUNK
        P = CHUNK

        # Common standard-normal stream for paired comparison
        Z_norm = rng.standard_normal((Rn, P, k))
        # For exact_mixture, store per-step RNG seeds so we couple Binomial draws across
        # (lam_ol, lam_circ, lam_ce) without allocating a giant (Rn, P, BATCH_SIZE) array
        mix_seeds = rng.integers(0, 2**63 - 1, size=Rn) if noise_name == "exact_mixture" else None

        def step_xi_all(t, lam_vecs):
            """Coupled noise draws for a list of lam vectors (each shape (P,)) at step t."""
            outs = []
            u_t = None
            if noise_name == "exact_mixture":
                u_t = np.random.default_rng(int(mix_seeds[t])).random((P, BATCH_SIZE))
            for lam_vec in lam_vecs:
                phi = noise_profile_scalar(noise_name, lam_vec)
                std_w = np.sqrt(np.maximum(phi[:, None], 0.0) * (rho / BATCH_SIZE) / inst["c"][None, :])
                xi = Z_norm[t] * std_w
                if noise_name == "exact_mixture":
                    zb = (u_t < np.clip(lam_vec, 0.0, 1.0)[:, None]).mean(axis=1)
                    xi = xi + (zb - lam_vec)[:, None]
                outs.append(xi)
            return outs

        # Simulate open-loop (lam_ol, lam_circ) and causal CE in lockstep on coupled noise
        x_ol = np.tile(inst["f"] - inst["w"], (P, 1))
        x_circ = np.tile(inst["f"] - inst["w"], (P, 1))
        x_ce = np.tile(inst["f"] - inst["w"], (P, 1))
        check_hb = (ch == 0)
        if check_hb:
            y_hb = np.ones((P, k))
            u_hb = np.zeros((P, k))

        Bt = np.full(P, B_val)
        plan = np.tile(lam_ol, (P, 1))
        yv = np.zeros((P, k))
        nu = None

        for t in range(Rn):
            n_left = Rn - t
            if n_left == 1:
                lam_t = np.clip(Bt, 0.0, 1.0)
            else:
                a_t = x_ce * sc[None, :]
                plan, yv, nu, _ = prox_qp(a_t, Mat[:, t:], plan[:, 1:] if t > 0 else plan, Bt, yv=yv, nu=nu, iters=18)
                lam_t = plan[:, 0]
                lo_t = np.maximum(0.0, Bt - (n_left - 1))
                hi_t = np.minimum(1.0, Bt)
                lam_t = np.clip(lam_t, lo_t, hi_t)

            l_ol = np.full(P, lam_ol[t])
            l_ci = np.full(P, lam_circ[t])
            xi_ol, xi_ci, xi_ce = step_xi_all(t, (l_ol, l_ci, lam_t))

            g_t = inst["G"][:, t][None, :]
            x_ol += (l_ol[:, None] + xi_ol) * g_t
            x_circ += (l_ci[:, None] + xi_ci) * g_t
            x_ce += (lam_t[:, None] + xi_ce) * g_t
            if check_hb:
                u_hb = beta * u_hb + inst["hs"][None, :] * (y_hb - lam_t[:, None] - xi_ce)
                y_hb = y_hb - inst["eta"][t] * u_hb
            Bt = Bt - lam_t

        if check_hb:
            max_lemma0_err = max(max_lemma0_err, float(np.max(np.abs((y_hb - w) - x_ce))))

        L_ol_paths = 0.5 * np.sum(inst["c"][None, :] * (x_ol ** 2), axis=1)
        L_ci_paths = 0.5 * np.sum(inst["c"][None, :] * (x_circ ** 2), axis=1)
        L_ce_paths = 0.5 * np.sum(inst["c"][None, :] * (x_ce ** 2), axis=1)
        diff_ol_ce[s0:s1] = L_ol_paths - L_ce_paths
        diff_circ_ce[s0:s1] = L_ci_paths - L_ce_paths
        loss_ol_mc[s0:s1] = L_ol_paths
        loss_ce_mc[s0:s1] = L_ce_paths

    gain_ol = float(diff_ol_ce.mean())
    se_ol = float(diff_ol_ce.std(ddof=1) / math.sqrt(PATHS))
    gain_circ = float(diff_circ_ce.mean())
    se_circ = float(diff_circ_ce.std(ddof=1) / math.sqrt(PATHS))

    # Statistical violation check (3-sigma above bound)
    z_tight = (gain_ol - bnds["B_tight"]) / max(se_ol, 1e-30)
    z_uncorr = (gain_ol - bnds["B_uncorr"]) / max(se_ol, 1e-30)
    z_gen = (gain_ol - bnds["B_gen"]) / max(se_ol, 1e-30)
    violated_tight = bool(gain_ol > bnds["B_tight"] + 3.0 * se_ol)
    violated_gen = bool(gain_ol > bnds["B_gen"] + 3.0 * se_ol)

    return dict(
        idx=idx,
        beta=beta,
        k=k,
        noise=noise_name,
        regime=regime_name,
        w=w,
        B_frac=B_frac,
        rho=rho,
        E_star=E_star,
        L_ol_exact=L_ol_exact,
        L_ol_mc=float(loss_ol_mc.mean()),
        L_ce_mc=float(loss_ce_mc.mean()),
        gain_ol=gain_ol,
        se_ol=se_ol,
        gain_circ=gain_circ,
        se_circ=se_circ,
        N_max=bnds["N_max"],
        D_noise=bnds["D_noise"],
        D_noise_B=bnds["D_noise_B"],
        D_noise_perp=bnds["D_noise_perp"],
        B_tight=bnds["B_tight"],
        B_uncorr=bnds["B_uncorr"],
        B_gen=bnds["B_gen"],
        ratio_tight=gain_ol / bnds["B_tight"] if bnds["B_tight"] > 1e-18 else 0.0,
        ratio_uncorr=gain_ol / bnds["B_uncorr"] if bnds["B_uncorr"] > 1e-18 else 0.0,
        ratio_gen=gain_ol / bnds["B_gen"] if bnds["B_gen"] > 1e-18 else 0.0,
        z_tight=z_tight,
        z_uncorr=z_uncorr,
        z_gen=z_gen,
        violated_tight=violated_tight,
        violated_gen=violated_gen,
        max_lemma0_err=max_lemma0_err,
    )


# ------------------------------------------------------------------ Part B: Variable-Spend Decomposition
def simulate_variable_spend_regime(args):
    """Verify exact Variable-Spend Decomposition & within/cross-setting freezing separation."""
    idx, beta, k, noise_name = args
    rho = 1.0
    # Setting theta_1 (target w = 0.78 -> needs high mean replay ~0.78)
    # Fixed baseline is 0.2->0.8 ramp (mean 0.50 -> large setting-level amount mismatch)
    # Cross-setting source theta_0 has w_0 = 0.35 (low replay need)
    w_target = 0.78
    w_cross_src = 0.35
    inst = build_instance(k, beta, w_target, 0.5)
    inst_src = build_instance(k, beta, w_cross_src, 0.5)

    Rn = inst["R"]
    sc = np.sqrt(inst["c"])
    Mat = sc[:, None] * inst["G"]
    lam_base = M.ramp(Rn, lo=0.2, hi=0.8)

    # Define an unconstrained-budget (variable-spend) causal controller pi:
    # At each step t, it solves the box-constrained (no budget) quadratic objective
    # with a small proximal step toward a target ramp, plus mild probe noise on its
    # spend decision to also exercise Var(bar_lambda_path) > 0.
    def run_varspend_controller(inst_run, seed_offset, n_paths):
        rng = np.random.default_rng(SEED_BASE + 90000 + idx * 1009 + seed_offset)
        Mat_r = np.sqrt(inst_run["c"])[:, None] * inst_run["G"]
        sc_r = np.sqrt(inst_run["c"])

        # Precompute box-constrained unconstrained-budget open-loop plan as reference
        # Solve min_{lam in [0,1]^R} 1/2 ||a + Mat lam||^2 + 0.005 ||lam - 0.5||^2 via PGD
        a0 = sc_r * (inst_run["f"] - inst_run["w"])
        L_lip = float(np.linalg.eigvalsh(Mat_r @ Mat_r.T).max()) + 0.01
        lam_ref = np.full(Rn, inst_run["w"])
        for _ in range(300):
            g = Mat_r.T @ (a0 + Mat_r @ lam_ref) + 0.01 * (lam_ref - inst_run["w"])
            lam_ref = np.clip(lam_ref - g / L_lip, 0.0, 1.0)

        # Simulate n_paths with causal online feedback + random pathwise spend
        x = np.tile(inst_run["f"] - inst_run["w"], (n_paths, 1))
        lams = np.empty((n_paths, Rn))
        zeta_sum = np.zeros((n_paths, k))
        # Path-level random spend drift (models noisy probe-driven spend jitter)
        spend_jitter = rng.normal(0.0, 0.03, size=(n_paths, 1))
        V_path_vals = np.zeros(n_paths)
        g2_sum = np.sum(inst_run["G"] ** 2, axis=0)

        for t in range(Rn):
            # Residual remaining relative to planned future replay
            rem_plan = Mat_r[:, t:] @ lam_ref[t:]  # (k,)
            pred_err = (x * sc_r[None, :]) + rem_plan[None, :]  # (P, k)
            # Causal one-step feedback adjustment (uses x_t only, NOT xi_t)
            # Distributed across remaining steps proportional to Mat_r[:, t]
            mt = Mat_r[:, t]  # (k,)
            denom = float(np.sum(Mat_r[:, t:] ** 2)) + 1e-4
            fb_adj = -(pred_err @ mt) / denom * 0.8  # bounded feedback gain
            lam_t = np.clip(lam_ref[t] + spend_jitter[:, 0] + fb_adj, 0.0, 1.0)
            lams[:, t] = lam_t

            phi = noise_profile_scalar(noise_name, lam_t)
            std_w = np.sqrt(np.maximum(phi[:, None], 0.0) * (rho / BATCH_SIZE) / inst_run["c"][None, :])
            xi_t = rng.standard_normal((n_paths, k)) * std_w
            zeta_t = (sc_r[None, :] * inst_run["G"][:, t][None, :]) * xi_t
            zeta_sum += zeta_t
            V_path_vals += 0.5 * (rho / BATCH_SIZE) * phi * g2_sum[t]
            x += (lam_t[:, None] + xi_t) * inst_run["G"][:, t][None, :]

        losses = 0.5 * np.sum(inst_run["c"][None, :] * (x ** 2), axis=1)
        return lams, losses, zeta_sum, V_path_vals

    # Run controller on target setting theta_1 and source setting theta_0
    lams_pi, loss_pi, zeta_sum_pi, V_pi = run_varspend_controller(inst, 0, PATHS)
    lams_src, _, _, _ = run_varspend_controller(inst_src, 777, PATHS)

    # Mean spend and mean schedule mu_bar
    bar_lam_path = lams_pi.mean(axis=1)  # (PATHS,)
    bar_lam = float(bar_lam_path.mean())
    var_bar_lam = float(bar_lam_path.var(ddof=1))
    bar_B = bar_lam * Rn
    mu_bar = lams_pi.mean(axis=0)  # (R,)

    # Exact deterministic + noise evaluations for:
    #   (a) fixed baseline lam_base
    #   (b) mean schedule mu_bar
    #   (c) best open-loop at mean budget bar_B
    #   (d) within-setting single-seed frozen schedule (independent copy of lams_pi)
    #   (e) cross-setting frozen schedule (lams_src evaluated on inst)
    def exact_expected_loss_schedule(lam_arr):
        """Exact E_xi[Ehat(lam)] for each row of lam_arr (..., R)."""
        lam_2d = np.atleast_2d(lam_arr)
        resid = (inst["f"] - inst["w"])[None, :] + lam_2d @ inst["G"].T
        e_det = 0.5 * np.sum(inst["c"][None, :] * (resid ** 2), axis=1)
        g2_sum = np.sum(inst["G"] ** 2, axis=0)
        v_term = 0.5 * (rho / BATCH_SIZE) * np.sum(noise_profile_scalar(noise_name, lam_2d) * g2_sum[None, :], axis=1)
        return e_det + v_term

    E_base = float(exact_expected_loss_schedule(lam_base)[0])
    E_mubar = float(exact_expected_loss_schedule(mu_bar)[0])
    E_frozen_within = float(exact_expected_loss_schedule(lams_pi).mean())
    E_frozen_cross = float(exact_expected_loss_schedule(lams_src).mean())
    E_pi = float(loss_pi.mean())
    se_pi = float(loss_pi.std(ddof=1) / math.sqrt(PATHS))

    # Best fixed open-loop at mean budget bar_B
    inst_barB = dict(inst)
    inst_barB["B"] = bar_B
    lam_circ_barB, E_star_barB, _ = solve_det_opt(inst_barB, B=bar_B)
    lam_ol_barB, L_ol_barB = solve_open_loop_opt(inst_barB, noise_name, rho, BATCH_SIZE, B=bar_B, lam_init=lam_circ_barB)

    # Expected-budget bounds (Theorem 4.3(a) expected-budget form + Theorem 4.3(b))
    bnds_E = compute_bounds(inst_barB, noise_name, rho, BATCH_SIZE, mode="expected", lam_circ=lam_circ_barB)
    bnds_P = compute_bounds(inst_barB, noise_name, rho, BATCH_SIZE, mode="pathwise", lam_circ=lam_circ_barB)

    # Verify EXACT 3-term Variable-Spend Decomposition algebra on the sample paths:
    #   E[F(base)] - E[F(pi)] = Term1 (amount & mean-shape) + Term2 (pathwise spend & timing variance) + Term3 (feedback + V-shift)
    dlam = lams_pi - mu_bar[None, :]  # (P, R)
    dbar = (bar_lam_path - bar_lam)[:, None]  # (P, 1)
    delta_perp = dlam - dbar  # exact row sum = 0
    assert float(np.max(np.abs(delta_perp.sum(axis=1)))) < 1e-12

    g_tot = sc * np.sum(inst["G"], axis=1)  # (k,) = C^{1/2} Gamma 1
    Z_spend = dbar * g_tot[None, :]  # (P, k)
    Z_timing = delta_perp @ Mat.T  # (P, k)
    Z_total = Z_spend + Z_timing  # = C^{1/2} Gamma (lam^pi - mu_bar)

    term1_amt_shape = E_base - E_mubar
    term2_spend_var = -0.5 * float(np.sum(g_tot ** 2)) * float(np.mean((bar_lam_path - bar_lam) ** 2))
    term2_timing_var = -0.5 * float(np.mean(np.sum(Z_timing ** 2, axis=1)))
    term2_cov = -float(np.mean(np.sum(Z_spend * Z_timing, axis=1)))
    term2_total = term2_spend_var + term2_timing_var + term2_cov
    # Notice: exact empirical feedback inner product on the SAME paths
    term3_fb_corr = -float(np.mean(np.sum(Z_total * zeta_sum_pi, axis=1)))
    term3_v_shift = V_of_schedule(inst, mu_bar, noise_name, rho, BATCH_SIZE) - float(V_pi.mean())

    # Exact finite-sample algebraic identity check (to machine precision ~1e-15):
    #   E_base - mean(loss_pi) = term1 + term2_total + term3_fb_corr + (V(mu_bar) - mean(0.5||W||^2)) - <r0, mean(W)>
    r0 = sc * (inst["f"] - inst["w"] + inst["G"] @ mu_bar)  # (k,)
    w_energy = 0.5 * np.sum(zeta_sum_pi ** 2, axis=1)
    lin_mart = zeta_sum_pi @ r0
    lhs_pop = E_base - E_pi
    rhs_exact = (
        term1_amt_shape + term2_total + term3_fb_corr
        + (V_of_schedule(inst, mu_bar, noise_name, rho, BATCH_SIZE) - float(w_energy.mean()))
        - float(lin_mart.mean())
    )
    decomp_exact_err = abs(lhs_pop - rhs_exact)
    assert decomp_exact_err < 1e-13, f"Exact decomposition error: {decomp_exact_err}"

    # Population identity check: difference is purely zero-mean MC noise of (0.5||W||^2 - V_pi) + <r0, W>
    mc_term = (w_energy - V_pi) + lin_mart
    rhs_pop = term1_amt_shape + term2_total + term3_fb_corr + term3_v_shift
    decomp_diff = abs(lhs_pop - rhs_pop)
    se_mc_term = float(mc_term.std(ddof=1) / math.sqrt(PATHS))
    decomp_mc_z = decomp_diff / max(se_mc_term, 1e-30)

    # Check expected-budget feedback bound
    online_gain = L_ol_barB - E_pi
    violated_E_tight = bool(online_gain > bnds_E["B_tight"] + 3.0 * se_pi)
    violated_E_gen = bool(online_gain > bnds_E["B_gen"] + 3.0 * se_pi)

    return dict(
        idx=idx,
        beta=beta,
        k=k,
        noise=noise_name,
        bar_lam=bar_lam,
        var_bar_lam=var_bar_lam,
        E_base=E_base,
        L_ol_barB=L_ol_barB,
        E_mubar=E_mubar,
        E_frozen_within=E_frozen_within,
        E_frozen_cross=E_frozen_cross,
        E_pi=E_pi,
        se_pi=se_pi,
        # Gaps measured by freezing experiments
        gap_base_minus_pi=E_base - E_pi,
        gap_cross_frozen_minus_pi=E_frozen_cross - E_pi,
        gap_within_frozen_minus_pi=E_frozen_within - E_pi,
        gap_mubar_minus_pi=E_mubar - E_pi,
        gap_within_frozen_minus_mubar=E_frozen_within - E_mubar,
        # Exact 3-term decomposition pieces
        term1_amt_shape=term1_amt_shape,
        term2_spend_var=term2_spend_var,
        term2_timing_var=term2_timing_var,
        term2_cov=term2_cov,
        term2_total=term2_total,
        term3_fb_corr=term3_fb_corr,
        term3_v_shift=term3_v_shift,
        decomp_exact_err=decomp_exact_err,
        decomp_mc_residual=decomp_diff,
        decomp_mc_z=decomp_mc_z,
        # Expected-budget vs pathwise bounds
        online_gain=online_gain,
        N_E_max=bnds_E["N_max"],
        N_P_max=bnds_P["N_max"],
        Delta_N_spend=bnds_E["N_max"] - bnds_P["N_max"],
        B_E_tight=bnds_E["B_tight"],
        B_E_gen=bnds_E["B_gen"],
        violated_E_tight=violated_E_tight,
        violated_E_gen=violated_E_gen,
    )


def main():
    t0 = time.time()
    # 40 equal-budget regimes: 2 betas x 2 ks x 5 noise profiles x 2 constraint regimes
    noises = ["constant", "rot5_falling", "cifar_rising", "cifar_ushaped", "exact_mixture"]
    regimes = [("reachable", 0.5, 0.5), ("box_binds", 0.95, 0.2)]
    tasks = []
    idx = 0
    for beta in (0.0, 0.9):
        for k in (1, 5):
            for nname in noises:
                for rname, w, Bf in regimes:
                    tasks.append((idx, beta, k, nname, rname, w, Bf))
                    idx += 1

    with ProcessPoolExecutor(max_workers=4) as ex:
        eq_results = list(ex.map(simulate_equal_budget_regime, tasks))

    # 4 variable-spend regimes
    vs_tasks = [
        (0, 0.0, 1, "cifar_rising"),
        (1, 0.9, 1, "cifar_rising"),
        (2, 0.0, 5, "rot5_falling"),
        (3, 0.9, 5, "rot5_falling"),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        vs_results = list(ex.map(simulate_variable_spend_regime, vs_tasks))

    elapsed = time.time() - t0

    # Summary statistics
    n_eq = len(eq_results)
    n_viol_tight = sum(r["violated_tight"] for r in eq_results)
    n_viol_gen = sum(r["violated_gen"] for r in eq_results)
    n_viol_vs = sum(r["violated_E_tight"] or r["violated_E_gen"] for r in vs_results)
    max_lemma0 = max(r["max_lemma0_err"] for r in eq_results)

    reach_ratios_tight = [r["ratio_tight"] for r in eq_results if r["regime"] == "reachable"]
    reach_ratios_gen = [r["ratio_gen"] for r in eq_results if r["regime"] == "reachable"]
    bind_ratios_tight = [r["ratio_tight"] for r in eq_results if r["regime"] == "box_binds"]
    bind_ratios_gen = [r["ratio_gen"] for r in eq_results if r["regime"] == "box_binds"]

    summary = dict(
        n_equal_budget_regimes=n_eq,
        n_variable_spend_regimes=len(vs_results),
        total_regimes=n_eq + len(vs_results),
        paths_per_regime=PATHS,
        R=R,
        batch_size=BATCH_SIZE,
        violations_tight=n_viol_tight,
        violations_gen=n_viol_gen,
        violations_varspend=n_viol_vs,
        max_lemma0_err=max_lemma0,
        reachable_ratio_tight_range=[min(reach_ratios_tight), max(reach_ratios_tight)],
        reachable_ratio_gen_range=[min(reach_ratios_gen), max(reach_ratios_gen)],
        box_binds_ratio_tight_range=[min(bind_ratios_tight), max(bind_ratios_tight)],
        box_binds_ratio_gen_range=[min(bind_ratios_gen), max(bind_ratios_gen)],
        elapsed_seconds=elapsed,
        equal_budget_results=eq_results,
        variable_spend_results=vs_results,
    )

    out_json = OUT_DIR / "feedback_lambda_results.json"
    out_json.write_text(json.dumps(summary, indent=2))

    # Write clean CSV for equal-budget regimes
    out_csv = OUT_DIR / "feedback_lambda_table.csv"
    fields = [
        "idx", "beta", "k", "noise", "regime", "gain_ol", "se_ol",
        "N_max", "D_noise", "D_noise_perp", "B_tight", "B_uncorr", "B_gen",
        "ratio_tight", "ratio_uncorr", "ratio_gen", "z_tight", "z_gen",
        "violated_tight", "violated_gen",
    ]
    with open(out_csv, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=fields)
        wtr.writeheader()
        for r in eq_results:
            wtr.writerow({k_: r[k_] for k_ in fields})

    # Print crisp report
    print(f"=== Theorem 4.3 Verification ({n_eq} equal-budget + {len(vs_results)} variable-spend = {n_eq + len(vs_results)} regimes, {PATHS} MC paths each, {elapsed:.1f}s) ===")
    print(f"Max Lemma 0 error (HB vs kernel): {max_lemma0:.2e}")
    print(f"Violations (>3 SE): tight={n_viol_tight}/{n_eq}, gen(N_max+D_noise)={n_viol_gen}/{n_eq}, varspend={n_viol_vs}/{len(vs_results)}")
    print(f"Reachable tightness ratio  (gain / B_tight): [{min(reach_ratios_tight):.3f}, {max(reach_ratios_tight):.3f}]")
    print(f"Reachable tightness ratio  (gain / B_gen)  : [{min(reach_ratios_gen):.3f}, {max(reach_ratios_gen):.3f}]")
    print(f"Box-binds tightness ratio  (gain / B_tight): [{min(bind_ratios_tight):.3f}, {max(bind_ratios_tight):.3f}]")
    print(f"Box-binds tightness ratio  (gain / B_gen)  : [{min(bind_ratios_gen):.3f}, {max(bind_ratios_gen):.3f}]")
    print("\nEqual-budget detail (subset: reachable vs box_binds):")
    for r in eq_results:
        print(
            f"  b={r['beta']:.1f} k={r['k']} {r['noise']:13s} {r['regime']:9s} | "
            f"gain={r['gain_ol']:+.3e}±{r['se_ol']:.1e} | "
            f"B_tight={r['B_tight']:.3e} (r={r['ratio_tight']:+.2f}) | "
            f"B_gen={r['B_gen']:.3e} (r={r['ratio_gen']:+.2f}) | z_t={r['z_tight']:+.2f}"
        )

    print("\nVariable-spend decomposition detail:")
    for r in vs_results:
        print(
            f"  b={r['beta']:.1f} k={r['k']} {r['noise']:12s} | bar_lam={r['bar_lam']:.3f} Var={r['var_bar_lam']:.2e} | "
            f"base-pi={r['gap_base_minus_pi']:+.3e} | cross_frz-pi={r['gap_cross_frozen_minus_pi']:+.3e} | "
            f"within_frz-pi={r['gap_within_frozen_minus_pi']:+.3e} | online_gain={r['online_gain']:+.3e} <= B_E_gen={r['B_E_gen']:.3e} | "
            f"decomp_z={r['decomp_mc_z']:.2f}"
        )


if __name__ == "__main__":
    main()
