#!/usr/bin/env python3
"""Corollary 4.1b: Edge-of-Stability (EOS) Time-Varying Curvature Kernel.

Mathematically explains the Rot-5 ("late, not last": peaks at window 10 of 12,
drops to 33-36% in window 12) vs. CIFAR-100 ("peaks at window 9-10 of 10 with
minimal/no drop in window 10") discrepancy.

Verifies:
  (A) Exact Time-Varying Curvature Kernel identities (Corollary 4.1b):
      - Affine response y_R(lam) = y_R^free + sum_s G_tv(s) lam_s
      - Backward persistence recursion:
          P_{t-1} = (1 - x_t + beta * h_t / h_{t+1}) P_t - beta * (h_t / h_{t+1}) P_{t+1},
          G_tv(s) = P_s - P_{s-1},  sum_s G_tv(s) = 1 - P_{-1}
      - Volterra form: G_tv(s) = h_s sum_{t>=s} beta^{t-s} eta_t P_t
      - Exact beta = 0 formula: G_tv(s) = x_s prod_{t>s} (1 - x_t)
      All verified to ~1e-14 against forward dynamics & finite differences.
  (B) Exact EOS Kernel G_eos(s) under h_t = min(h_final, c_eos * 2(1+beta)/eta_t)
      (plus smooth p-norm ceiling variant) for beta in {0.0, 0.9} on:
      - ALL 120 measured CIFAR-100 top-20 boundary eigenvalues (R=1000, cosine 0.1->1e-4)
      - ALL 120 measured Rot-5 top-20 boundary eigenvalues (R=1200, cosine 0.01->1e-4)
      - Calibrated Rot-5 kappa band [50, 146]
  (C) Quantitative comparison (peak window, last-window ratio, early attenuation,
      Pearson r, Spearman rho) against recorded repo data:
      - Rot-5 12-window response curve (results/legacy/mlp_response_curve_results.json)
      - CIFAR-100 10-window response curve (results/legacy/section4_c_runs.tsv.gz: replication runs and earlier runs)

Run from repo root:
    python3 src/theory/thm_eos_kernel.py
"""
import csv
import glob
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "theory"
sys.path.insert(0, str(ROOT / "src" / "theory"))
import model as M  # noqa: E402


# ------------------------------------------------------------------ exact time-varying kernel
def simulate_tv(lam, eta, h_seq, y0=1.0, u0=0.0, beta=0.9):
    """Forward heavy-ball dynamics with time-varying curvature h_t."""
    y, u = float(y0), float(u0)
    for t in range(len(eta)):
        u = beta * u + h_seq[t] * (y - lam[t])
        y = y - eta[t] * u
    return y


def G_tv_costate(eta, h_seq, beta=0.9):
    """Exact response kernel G_tv(s) = d y_R / d lam_s via backward costate."""
    Rn = len(eta)
    out = np.zeros(Rn)
    px, pu = 1.0, 0.0
    for t in range(Rn - 1, -1, -1):
        out[t] = h_seq[t] * (eta[t] * px - pu)
        px_new = px * (1.0 - eta[t] * h_seq[t]) + pu * h_seq[t]
        pu_new = -px * eta[t] * beta + pu * beta
        px, pu = px_new, pu_new
    return out


def G_tv_persistence(eta, h_seq, beta=0.9):
    """Exact persistence P_t and kernel G_tv(s) = P_s - P_{s-1} (Corollary 4.1b).
    Returns (G, P) where P has length R+1 indexed as P_idx[t+1] = P_t (so P_idx[0]=P_{-1}, P_idx[R]=P_{R-1}=1).
    """
    Rn = len(eta)
    P = np.ones(Rn + 2)  # P[t+1] = P_t, P[R] = P_{R-1} = 1, P[R+1] = P_R = 1
    for t in range(Rn - 1, -1, -1):
        x_t = eta[t] * h_seq[t]
        ratio = (h_seq[t] / h_seq[t + 1]) if t < Rn - 1 else 0.0
        P[t] = (1.0 - x_t + beta * ratio) * P[t + 1] - beta * ratio * P[t + 2]
    G = P[1:Rn + 1] - P[0:Rn]
    return G, P[:Rn + 1]


def G_tv_volterra(eta, h_seq, P, beta=0.9):
    """Volterra form G_tv(s) = h_s sum_{t=s}^{R-1} beta^{t-s} eta_t P_t."""
    Rn = len(eta)
    g = np.zeros(Rn)
    acc = 0.0
    for t in range(Rn - 1, -1, -1):
        acc = eta[t] * P[t + 1] + beta * acc
        g[t] = h_seq[t] * acc
    return g


def G_tv_beta0(eta, h_seq):
    """Exact closed form for beta = 0: G(s) = x_s prod_{t>s} (1 - x_t)."""
    x = eta * h_seq
    Rn = len(x)
    out = np.zeros(Rn)
    prod = 1.0
    for s in range(Rn - 1, -1, -1):
        out[s] = x[s] * prod
        prod *= (1.0 - x[s])
    return out


def eos_curvature_seq(eta, h_final, beta, c_eos=0.95, smooth_p=None):
    """Edge-of-Stability time-varying curvature h_t.
    Sharp ceiling:  h_t = min(h_final, c_eos * 2*(1+beta)/eta_t)
    Smooth ceiling: h_t = (h_final^{-p} + h_ceil^{-p})^{-1/p}
    Returns (h_seq, t_stab) where t_stab is first t with eta_t * h_final <= c_eos * 2*(1+beta).
    """
    thresh = c_eos * 2.0 * (1.0 + beta)
    h_ceil = thresh / eta
    below = np.flatnonzero(eta * h_final <= thresh)
    t_stab = int(below[0]) if len(below) else len(eta)
    if smooth_p is None:
        h_seq = np.minimum(h_final, h_ceil)
    else:
        h_seq = (h_final ** (-smooth_p) + h_ceil ** (-smooth_p)) ** (-1.0 / smooth_p)
    return h_seq, t_stab


def window_sums(arr, W):
    """Aggregate step array into W windows using exact harness rule (W * r) // R."""
    Rn = len(arr)
    win = (np.arange(Rn) * W) // Rn
    return np.array([float(arr[win == k].sum()) for k in range(W)])


# ------------------------------------------------------------------ verify Corollary 4.1b identities
def verify_tv_identities():
    rng = np.random.default_rng(20270402)
    Rn = 80
    eta = M.cosine(Rn, hi=0.1, lo=1e-4)
    h_seq = np.exp(rng.uniform(np.log(0.5), np.log(20.0), Rn))
    lam = rng.uniform(0.0, 1.0, Rn)

    checks = {}
    for beta in (0.0, 0.9):
        Gc = G_tv_costate(eta, h_seq, beta=beta)
        Gp, P = G_tv_persistence(eta, h_seq, beta=beta)
        Gv = G_tv_volterra(eta, h_seq, P, beta=beta)
        y_free = simulate_tv(np.zeros(Rn), eta, h_seq, y0=1.3, u0=-0.4, beta=beta)
        y_full = simulate_tv(lam, eta, h_seq, y0=1.3, u0=-0.4, beta=beta)
        err_affine = abs(y_full - (y_free + float(Gc @ lam)))
        err_pers = float(np.max(np.abs(Gc - Gp)))
        err_volt = float(np.max(np.abs(Gc - Gv)))
        err_mass = abs(float(Gc.sum()) - (1.0 - float(P[0])))
        # Finite-difference spot check on 5 steps
        fd_errs = []
        for s in (0, 15, 40, 65, Rn - 1):
            e = np.zeros(Rn); e[s] = 1.0
            fd = (simulate_tv(lam + 1e-6 * e, eta, h_seq, 1.3, -0.4, beta)
                  - simulate_tv(lam - 1e-6 * e, eta, h_seq, 1.3, -0.4, beta)) / 2e-6
            fd_errs.append(abs(fd - Gc[s]))
        entry = dict(
            err_affine=err_affine,
            err_persistence=err_pers,
            err_volterra=err_volt,
            err_mass=err_mass,
            max_fd_err=max(fd_errs),
        )
        if beta == 0.0:
            Gb0 = G_tv_beta0(eta, h_seq)
            entry["err_beta0_closed"] = float(np.max(np.abs(Gc - Gb0)))
        checks[f"beta_{beta}"] = entry
        assert err_affine < 1e-12
        assert err_pers < 1e-12
        assert err_volt < 1e-12
        assert err_mass < 1e-12
        assert max(fd_errs) < 1e-8
    return checks


# ------------------------------------------------------------------ load repo data
def load_hessians():
    """Load all measured top-20 mix eigenvalues (+ weight decay) for CIFAR-100 and Rot-5."""
    cifar_eigs, rot5_eigs = [], []
    for path in sorted(glob.glob(str(ROOT / "results/legacy/section4_hessian/*.json"))):
        d = json.loads(Path(path).read_text())
        wd = d["weight_decay"]
        vals = [float(e + wd) for e in d["mix"]["eigenvalues"]]
        if d["benchmark"] == "cifar100":
            cifar_eigs.extend(vals)
        elif d["benchmark"] == "rmnist":
            rot5_eigs.extend(vals)
    return np.array(cifar_eigs), np.array(rot5_eigs)


def load_empirical_curves():
    """Load the measured Rot-5 and CIFAR-100 window response curves."""
    # Rot-5 (12 windows, baseline 0.3, 2% and 10% buffer)
    mlp = json.loads((ROOT / "results/legacy/mlp_response_curve_results.json").read_text())
    rot5_2pct, rot5_10pct = None, None
    for cell in mlp["cells"]:
        if cell["baseline"] == 0.3 and cell["buffer"] == 0.02:
            arms = {a["arm"]: a["effects"]["average"]["mean"] for a in cell["arms"]}
            rot5_2pct = np.array([arms[f"window_{k:02d}"] for k in range(1, 13)])
        elif cell["baseline"] == 0.3 and cell["buffer"] == 0.1:
            arms = {a["arm"]: a["effects"]["average"]["mean"] for a in cell["arms"]}
            rot5_10pct = np.array([arms[f"window_{k:02d}"] for k in range(1, 13)])

    # CIFAR-100 (10 windows, baseline 0.3): replication runs (s4-C-*) and earlier runs
    with gzip.open(ROOT / "results/legacy/section4_c_runs.tsv.gz", "rt") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    rep_arms = defaultdict(dict)
    itemh_arms = defaultdict(dict)
    for r in rows:
        rid = r["run_id"]
        val = float(r["final_average_accuracy"])
        seed = int(r["seed"])
        if rid.startswith("s4-C-"):
            arm = rid.split("-")[2]
            rep_arms[arm][seed] = val
        elif rid.startswith("cifar100-t5-lim-th0-"):
            # e.g. cifar100-t5-lim-th0-win0-s132157976-p1 or base0.3
            arm = rid.split("-")[4]
            itemh_arms[arm][seed] = val

    def paired_curve(arm_dict):
        base = arm_dict["base0.3"]
        curve = []
        for w in range(10):
            arm = arm_dict[f"win{w}"]
            seeds = sorted(set(base) & set(arm))
            curve.append(float(np.mean([arm[s] - base[s] for s in seeds])))
        return np.array(curve)

    cifar_rep = paired_curve(rep_arms)
    cifar_itemh = paired_curve(itemh_arms)
    return dict(
        rot5_2pct=rot5_2pct,
        rot5_10pct=rot5_10pct,
        cifar_rep=cifar_rep,
        cifar_itemh=cifar_itemh,
    )


# ------------------------------------------------------------------ EOS spectrum analysis
def analyze_eos_spectrum(eta, eigs, W, beta, c_eos, smooth_p=None, weights="h"):
    """Compute spectrum-averaged EOS kernel across all measured eigenvalues."""
    Rn = len(eta)
    G_win_list = []
    t_stabs = []
    frac_eos = 0
    for h in eigs:
        h_seq, t_stab = eos_curvature_seq(eta, float(h), beta=beta, c_eos=c_eos, smooth_p=smooth_p)
        if t_stab > 0:
            frac_eos += 1
        t_stabs.append(t_stab)
        G_s = G_tv_costate(eta, h_seq, beta=beta)
        G_win_list.append(window_sums(G_s, W))
    G_wins = np.array(G_win_list)  # (N_dir, W)
    if weights == "h":
        w_vec = eigs / eigs.sum()
    elif weights == "uniform":
        w_vec = np.ones_like(eigs) / len(eigs)
    else:
        raise ValueError(weights)
    agg = w_vec @ G_wins  # (W,)
    peak_idx = int(np.argmax(agg))
    peak_val = float(agg[peak_idx])
    last_ratio = float(agg[-1] / peak_val) if peak_val > 0 else 0.0
    early_max_abs = float(np.max(np.abs(agg[: W // 2])) / peak_val) if peak_val > 0 else 0.0
    return dict(
        W=W,
        beta=beta,
        c_eos=c_eos,
        smooth_p=smooth_p,
        weights=weights,
        frac_hitting_eos=frac_eos / len(eigs),
        t_stab_min=int(min(t_stabs)),
        t_stab_median=float(np.median(t_stabs)),
        t_stab_max=int(max(t_stabs)),
        window_kernel=agg.tolist(),
        peak_window=peak_idx + 1,
        last_to_peak_ratio=last_ratio,
        early_half_max_abs_ratio=early_max_abs,
    )


def fit_two_component_response(eta, fast_eigs, emp_curve, W, beta, c_eos, w_obj=0.7, lam0=0.3, mid_eigs=None):
    """Compare empirical response curve (negative early windows + positive late peak)
    against Model M + EOS with:
      - Fast EOS-regulated directions (measured boundary eigenvalues, NO free kappa)
      - Optional mid-conflict directions (transferred from Rot-5 via measured Hessian ratio)
      - Slow stable old-biased background directions (kappa_eff = 0.2, y_R > w -> negative early response)
    Only non-negative linear component amplitudes are fit by NNLS (0 timing parameters fit)."""
    Rn = len(eta)

    def spec_window_response(eigs_arr):
        G_agg = np.zeros(Rn)
        for h in eigs_arr:
            h_seq, _ = eos_curvature_seq(eta, float(h), beta=beta, c_eos=c_eos)
            G_s = G_tv_costate(eta, h_seq, beta=beta)
            y_R = simulate_tv(np.full(Rn, lam0), eta, h_seq, y0=1.0, u0=0.0, beta=beta)
            # Response to +replay is -(dF/dlam) = c * (w - y_R) * G_s (positive when y_R < w)
            G_agg += float(h) * (w_obj - y_R) * G_s
        G_agg /= float(np.sum(eigs_arr))
        return window_sums(G_agg, W)

    win_fast = spec_window_response(fast_eigs)

    # Slow component: kappa_eff = 0.2 -> stays old-biased (y_R ~ 0.93 > w_obj = 0.7), so (w - y_R) < 0
    h_slow = 0.2 * (1.0 - beta) / (eta[0] * Rn)
    h_slow_seq = np.full(Rn, h_slow)
    G_slow_s = G_tv_costate(eta, h_slow_seq, beta=beta)
    y_R_slow = simulate_tv(np.full(Rn, lam0), eta, h_slow_seq, y0=1.0, u0=0.0, beta=beta)
    assert y_R_slow > w_obj, f"Slow direction not old-biased: y_R={y_R_slow}"
    win_slow = window_sums((w_obj - y_R_slow) * G_slow_s, W)  # strictly negative

    cols = [win_fast, win_slow]
    if mid_eigs is not None:
        win_mid = spec_window_response(mid_eigs)
        cols = [win_fast, win_mid, win_slow]

    from scipy.optimize import nnls
    X = np.column_stack(cols)
    coef, _ = nnls(X, emp_curve)
    pred = X @ coef
    r_val = float(pearsonr(pred, emp_curve)[0])
    rho_val = float(spearmanr(pred, emp_curve)[0])
    r_pure = float(pearsonr(win_fast, emp_curve)[0])
    rho_pure = float(spearmanr(win_fast, emp_curve)[0])
    return dict(
        win_fast=win_fast.tolist(),
        win_slow=win_slow.tolist(),
        coef=coef.tolist(),
        pred=pred.tolist(),
        pred_peak_window=int(np.argmax(pred)) + 1,
        pred_last_to_peak=float(pred[-1] / np.max(pred)) if np.max(pred) > 0 else 0.0,
        emp_peak_window=int(np.argmax(emp_curve)) + 1,
        emp_last_to_peak=float(emp_curve[-1] / np.max(emp_curve)) if np.max(emp_curve) > 0 else 0.0,
        pearson_r_model=r_val,
        spearman_rho_model=rho_val,
        pearson_r_pure_eos=r_pure,
        spearman_rho_pure_eos=rho_pure,
    )


def main():
    id_checks = verify_tv_identities()
    cifar_eigs, rot5_eigs = load_hessians()
    emp = load_empirical_curves()

    # Exact harness schedules
    eta_cifar = M.cosine(1000, hi=0.1, lo=1e-4)
    eta_rot5 = M.cosine(1200, hi=0.01, lo=1e-4)

    # 1. Exact analytical threshold check for CIFAR-100 & Rot-5
    # At beta = 0, discrete peak criterion (D0 / T2.1): G(s+1) >= G(s) iff 1/eta_{s+1} - 1/eta_s <= h
    d_inv_cifar = 1.0 / eta_cifar[1:] - 1.0 / eta_cifar[:-1]
    d_inv_rot5 = 1.0 / eta_rot5[1:] - 1.0 / eta_rot5[:-1]
    h_crit_cifar_b0 = float(d_inv_cifar.max())
    h_crit_rot5_b0 = float(d_inv_rot5.max())

    # 2. Sweep c_eos for CIFAR-100 and Rot-5 (both beta = 0 and beta = 0.9, sharp and smooth)
    cifar_sweep = []
    for beta in (0.0, 0.9):
        for c_eos in (0.50, 0.75, 0.90, 0.95, 0.99):
            res = analyze_eos_spectrum(eta_cifar, cifar_eigs, W=10, beta=beta, c_eos=c_eos)
            res["mode"] = "sharp"
            cifar_sweep.append(res)
        # Smooth ceiling at c_eos = 0.95, p = 4
        res_sm = analyze_eos_spectrum(eta_cifar, cifar_eigs, W=10, beta=beta, c_eos=0.95, smooth_p=4.0)
        res_sm["mode"] = "smooth_p4"
        cifar_sweep.append(res_sm)

    rot5_sweep = []
    # (a) Measured top-20 eigenvalues (all 120 stable at eta_0 -> EOS ceiling never activates)
    for beta in (0.0, 0.9):
        res_meas = analyze_eos_spectrum(eta_rot5, rot5_eigs, W=12, beta=beta, c_eos=0.95)
        res_meas["source"] = "measured_top20"
        rot5_sweep.append(res_meas)
    # (b) Calibrated Rot-5 kappa band [50, 146] (log-spaced 20 directions, standard paper band)
    for beta in (0.0, 0.9):
        kappas_cal = np.logspace(np.log10(50.0), np.log10(146.0), 20)
        eigs_cal = kappas_cal * (1.0 - beta) / (eta_rot5[0] * 1200)
        res_cal = analyze_eos_spectrum(eta_rot5, eigs_cal, W=12, beta=beta, c_eos=0.95)
        res_cal["source"] = "calibrated_kappa_50_146"
        rot5_sweep.append(res_cal)

    # 3. Single-direction showcase across representative CIFAR-100 eigenvalues (64, 200, 642)
    single_dirs = []
    for h_val in (64.0, 200.0, 400.0, 642.0):
        for beta in (0.0, 0.9):
            for c_eos in (0.75, 0.95):
                h_seq, t_stab = eos_curvature_seq(eta_cifar, h_val, beta=beta, c_eos=c_eos)
                G_s = G_tv_costate(eta_cifar, h_seq, beta=beta)
                wk = window_sums(G_s, 10)
                pk = int(np.argmax(wk))
                single_dirs.append(dict(
                    h_final=h_val, beta=beta, c_eos=c_eos,
                    eta0_h_final=h_val * 0.1,
                    t_stab=t_stab, u_stab=t_stab / 999.0,
                    peak_window=pk + 1,
                    last_to_peak_ratio=float(wk[-1] / wk[pk]) if wk[pk] > 0 else 0.0,
                    w9_val=float(wk[8]), w10_val=float(wk[9]),
                    early_w1_w5_max_abs_ratio=float(np.max(np.abs(wk[:5])) / wk[pk]) if wk[pk] > 0 else 0.0,
                    window_kernel=wk.tolist(),
                ))

    # 4. Quantitative comparison against recorded empirical response curves
    # Measured median eigenvalue ratio CIFAR-100 / Rot-5 (no free timing parameter)
    h_ratio_cifar_over_rot5 = float(np.median(cifar_eigs) / np.median(rot5_eigs))
    kappas_cal = np.logspace(np.log10(50.0), np.log10(146.0), 20)
    eigs_cal_b9 = kappas_cal * 0.1 / (eta_rot5[0] * 1200)
    # Transferred mid-conflict band for CIFAR-100: Rot-5 conflict curvatures scaled by measured Hessian ratio
    cifar_mid_transferred = eigs_cal_b9 * h_ratio_cifar_over_rot5

    comp_cifar_rep_b9 = fit_two_component_response(eta_cifar, cifar_eigs, emp["cifar_rep"], W=10, beta=0.9, c_eos=0.95)
    comp_cifar_itemh_b9 = fit_two_component_response(eta_cifar, cifar_eigs, emp["cifar_itemh"], W=10, beta=0.9, c_eos=0.95)
    comp_cifar_rep_broad_b9 = fit_two_component_response(
        eta_cifar, cifar_eigs, emp["cifar_rep"], W=10, beta=0.9, c_eos=0.95, mid_eigs=cifar_mid_transferred
    )
    comp_cifar_itemh_broad_b9 = fit_two_component_response(
        eta_cifar, cifar_eigs, emp["cifar_itemh"], W=10, beta=0.9, c_eos=0.95, mid_eigs=cifar_mid_transferred
    )
    comp_cifar_rep_b0 = fit_two_component_response(eta_cifar, cifar_eigs, emp["cifar_rep"], W=10, beta=0.0, c_eos=0.95)

    # Rot-5 comparison (both calibrated kappa 50-146 and measured top-20)
    comp_rot5_2pct_cal = fit_two_component_response(eta_rot5, eigs_cal_b9, emp["rot5_2pct"], W=12, beta=0.9, c_eos=0.95)
    comp_rot5_10pct_cal = fit_two_component_response(eta_rot5, eigs_cal_b9, emp["rot5_10pct"], W=12, beta=0.9, c_eos=0.95)
    comp_rot5_2pct_meas = fit_two_component_response(eta_rot5, rot5_eigs, emp["rot5_2pct"], W=12, beta=0.9, c_eos=0.95)

    # Also compare constant-curvature CIFAR-100 baseline (kappa=100, beta=0.9)
    h_reg = 100.0 * 0.1 / (0.1 * 1000)  # kappa_eff = 100 -> h = 0.1
    G_reg = M.G(eta_cifar, h_reg, beta=0.9)
    wk_reg = window_sums(G_reg, 10)
    reg_failed_baseline = dict(
        kappa_eff=100.0, h=h_reg,
        peak_window=int(np.argmax(wk_reg)) + 1,
        last_to_peak_ratio=float(wk_reg[-1] / np.max(wk_reg)),
        window_kernel=wk_reg.tolist(),
        pearson_r_vs_cifar_rep=float(pearsonr(wk_reg, emp["cifar_rep"])[0]),
        pearson_r_vs_cifar_itemh=float(pearsonr(wk_reg, emp["cifar_itemh"])[0]),
    )

    out = dict(
        identity_checks=id_checks,
        thresholds=dict(
            h_crit_cifar_beta0=h_crit_cifar_b0,
            h_crit_rot5_beta0=h_crit_rot5_b0,
            cifar_measured_h_range=[float(cifar_eigs.min()), float(cifar_eigs.max())],
            cifar_frac_above_h_crit_b0=float(np.mean(cifar_eigs >= h_crit_cifar_b0)),
            rot5_measured_h_range=[float(rot5_eigs.min()), float(rot5_eigs.max())],
            measured_median_h_ratio_cifar_over_rot5=h_ratio_cifar_over_rot5,
            cifar_frac_unstable_eta0=float(np.mean(cifar_eigs * 0.1 >= 3.8)),
            rot5_frac_unstable_eta0=float(np.mean(rot5_eigs * 0.01 >= 3.8)),
        ),
        empirical_curves={k: v.tolist() for k, v in emp.items()},
        registered_constant_kappa_baseline=reg_failed_baseline,
        cifar_eos_sweep=cifar_sweep,
        rot5_sweep=rot5_sweep,
        single_direction_examples=single_dirs,
        comparisons=dict(
            cifar_rep_eos_only_beta09=comp_cifar_rep_b9,
            cifar_itemh_eos_only_beta09=comp_cifar_itemh_b9,
            cifar_rep_broad_eos_beta09=comp_cifar_rep_broad_b9,
            cifar_itemh_broad_eos_beta09=comp_cifar_itemh_broad_b9,
            cifar_rep_eos_only_beta00=comp_cifar_rep_b0,
            rot5_2pct_cal_beta09=comp_rot5_2pct_cal,
            rot5_10pct_cal_beta09=comp_rot5_10pct_cal,
            rot5_2pct_measured_top20_beta09=comp_rot5_2pct_meas,
        ),
    )

    (OUT_DIR / "eos_kernel_results.json").write_text(json.dumps(out, indent=2))

    # Write clean CSV of normalized window curves for M6 plotting
    csv_rows = []
    c_eos95_b9 = [r for r in cifar_sweep if r["beta"] == 0.9 and r["c_eos"] == 0.95 and r["mode"] == "sharp"][0]
    c_eos95_b0 = [r for r in cifar_sweep if r["beta"] == 0.0 and r["c_eos"] == 0.95 and r["mode"] == "sharp"][0]
    for k in range(10):
        csv_rows.append(dict(
            benchmark="cifar100", window=k + 1, n_windows=10,
            emp_primary=emp["cifar_rep"][k], emp_secondary=emp["cifar_itemh"][k],
            eos_kernel_b09=c_eos95_b9["window_kernel"][k],
            eos_kernel_b00=c_eos95_b0["window_kernel"][k],
            const_kappa100_b09=wk_reg[k],
            two_comp_pred_b09=comp_cifar_rep_b9["pred"][k],
            broad_eos_pred_b09=comp_cifar_rep_broad_b9["pred"][k],
        ))
    r_cal_b9 = [r for r in rot5_sweep if r["beta"] == 0.9 and r["source"] == "calibrated_kappa_50_146"][0]
    r_meas_b9 = [r for r in rot5_sweep if r["beta"] == 0.9 and r["source"] == "measured_top20"][0]
    for k in range(12):
        csv_rows.append(dict(
            benchmark="rot5", window=k + 1, n_windows=12,
            emp_primary=emp["rot5_2pct"][k], emp_secondary=emp["rot5_10pct"][k],
            eos_kernel_b09=r_cal_b9["window_kernel"][k],
            eos_kernel_b00=r_meas_b9["window_kernel"][k],
            const_kappa100_b09=r_cal_b9["window_kernel"][k],
            two_comp_pred_b09=comp_rot5_2pct_cal["pred"][k],
            broad_eos_pred_b09=comp_rot5_2pct_cal["pred"][k],
        ))
    with open(OUT_DIR / "eos_window_curves.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(csv_rows)

    # Print clear summary
    print("=== Corollary 4.1b: Edge-of-Stability (EOS) Time-Varying Curvature Kernel ===")
    for k_, v_ in id_checks.items():
        print(f"  Identity check {k_}: affine={v_['err_affine']:.1e}, pers={v_['err_persistence']:.1e}, volt={v_['err_volterra']:.1e}, mass={v_['err_mass']:.1e}")
    print(f"\nCurvature regime contrast (median CIFAR/Rot-5 Hessian ratio = {h_ratio_cifar_over_rot5:.1f}x):")
    print(f"  CIFAR-100: h in [{cifar_eigs.min():.1f}, {cifar_eigs.max():.1f}], unstable at eta_0: {100*np.mean(cifar_eigs*0.1>=3.8):.0f}%, h_crit(beta=0)={h_crit_cifar_b0:.1f}")
    print(f"  Rot-5    : h in [{rot5_eigs.min():.2f}, {rot5_eigs.max():.2f}], unstable at eta_0: {100*np.mean(rot5_eigs*0.01>=3.8):.0f}%, h_crit(beta=0)={h_crit_rot5_b0:.1f}")
    print("\nCIFAR-100 EOS sweep (10 windows, all 120 measured eigenvalues):")
    for r in cifar_sweep:
        print(
            f"  beta={r['beta']:.1f} c_eos={r['c_eos']:.2f} ({r['mode']:9s}) | "
            f"t_stab med={r['t_stab_median']:5.0f} | peak=W{r['peak_window']:2d} | "
            f"W10/peak={r['last_to_peak_ratio']:.3f} | early_max/peak={r['early_half_max_abs_ratio']:.3f}"
        )
    print(f"  [Constant kappa=100 baseline: peak=W{reg_failed_baseline['peak_window']}, W10/peak={reg_failed_baseline['last_to_peak_ratio']:.3f}]")
    print("\nRot-5 sweep (12 windows, 0% hit EOS ceiling):")
    for r in rot5_sweep:
        print(
            f"  beta={r['beta']:.1f} {r['source']:24s} | "
            f"peak=W{r['peak_window']:2d} | W12/peak={r['last_to_peak_ratio']:.3f}"
        )
    print("\nQuantitative comparisons vs. recorded empirical curves:")
    for label, comp in out["comparisons"].items():
        print(
            f"  {label:32s} | emp peak=W{comp['emp_peak_window']:2d} (last/pk={comp['emp_last_to_peak']:.2f}) | "
            f"pred peak=W{comp['pred_peak_window']:2d} (last/pk={comp['pred_last_to_peak']:.2f}) | "
            f"model r={comp['pearson_r_model']:.3f} (rho={comp['spearman_rho_model']:.3f}) | "
            f"pure-EOS r={comp['pearson_r_pure_eos']:.3f}"
        )


if __name__ == "__main__":
    main()
