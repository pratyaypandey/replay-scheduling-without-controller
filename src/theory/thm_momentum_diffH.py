#!/usr/bin/env python3
"""Corollary 4.1a: Unified Momentum (beta = 0.9) & Non-Shared Hessian (H_o != H_n) Numerics.

Uses src/theory/model2.py (exact non-commuting quadratic heavy-ball dynamics + exact
costate grad_lam) to map how Section 4's response-curve predictions degrade
gracefully as the shared-Hessian assumption (A1) is progressively violated across
the ranges measured by the Hessian probes (results/legacy/section4_hessian/):
  - Subspace overlap: 1.0 -> 0.8 -> 0.5 -> 0.4 -> 0.2  (measured: 0.38-0.82)
  - Curvature ratio h_new / h_old: 1.0 -> 1.7 -> 2.5 -> 3.7 -> 4.0  (measured medians: 1.65-3.69)
  - Plus old-dominant check h_new / h_old in {0.5, 0.25} (checks the predicted sign flip when the old task is sharper)
  - Both beta = 0.9 (harness momentum) and beta = 0.0 (GD baseline)

Outputs clean JSON + CSV files in results/theory/ for figure generation:
  - momentum_diffH_results.json
  - momentum_diffH_grid.csv
  - momentum_diffH_curves.csv

Run from repo root:
    python3 src/theory/thm_momentum_diffH.py
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "theory"
sys.path.insert(0, str(ROOT / "src" / "theory"))
import model as M  # noqa: E402
import model2 as M2  # noqa: E402

SEED = 20270403


def build_hessian_pair(rng, d_top, ratio_n_over_o, overlap, kappa_lo, kappa_hi, eta0, Rn, beta):
    """Construct d = 2 * d_top dimensional SPD matrices (Ho, Hn) with:
      - Ho top-d_top eigenvalues log-spaced in kappa_eff in [kappa_lo, kappa_hi],
        bottom-d_top eigenvalues small bulk (0.05 * h_min) so top-d_top subspace is well-defined;
      - Hn = Q (ratio_n_over_o * Ho) Q^T where Q rotates each top eigenvector e_i by angle theta
        into e_{d_top + i}, with cos^2(theta) = overlap EXACTLY (plus random orthogonal mixing
        within each d_top block so Ho and Hn genuinely do not commute when overlap < 1).
    Returns (Ho, Hn, exact_overlap, rel_commutator).
    """
    d = 2 * d_top
    kappas = np.logspace(np.log10(kappa_lo), np.log10(kappa_hi), d_top)
    h_top = kappas * (1.0 - beta) / (eta0 * Rn)
    h_bulk = np.linspace(0.05 * h_top[0], 0.10 * h_top[0], d_top)
    eigs_o = np.concatenate([h_top, h_bulk])

    # Random orthogonal basis for Ho (or canonical basis without loss of generality)
    Ho = np.diag(eigs_o)

    # Exact orthogonal Givens block mixing top block and bottom block with angle theta:
    # Q(0) = I (exact commuting shared-Hessian limit at overlap = 1.0),
    # and for overlap < 1.0 uses a random orthogonal U across seeds with exact top-d_top overlap = cos^2(theta).
    c_th = math.sqrt(np.clip(overlap, 0.0, 1.0))
    s_th = math.sqrt(max(0.0, 1.0 - c_th * c_th))
    U, _ = np.linalg.qr(rng.standard_normal((d_top, d_top)))
    I_top = np.eye(d_top)
    Q = np.block([
        [c_th * I_top, -s_th * U],
        [s_th * U.T,    c_th * I_top],
    ])
    # Verify orthogonality
    assert np.max(np.abs(Q.T @ Q - np.eye(d))) < 1e-12

    eigs_n = ratio_n_over_o * eigs_o
    Hn = Q @ np.diag(eigs_n) @ Q.T
    Hn = 0.5 * (Hn + Hn.T)

    # Verify exact top-d_top subspace overlap = (1/d_top) ||Vo_top^T Vn_top||_F^2
    _, Vo = np.linalg.eigh(Ho)
    _, Vn = np.linalg.eigh(Hn)
    Vo_top = Vo[:, -d_top:]
    Vn_top = Vn[:, -d_top:]
    ov_meas = float(np.sum((Vo_top.T @ Vn_top) ** 2) / d_top)
    comm = M2.commutator_norm(Ho, Hn) / max(np.linalg.norm(Ho, "fro") * np.linalg.norm(Hn, "fro"), 1e-30)
    return Ho, Hn, ov_meas, float(comm)


def window_sums(arr, W):
    Rn = len(arr)
    win = (np.arange(Rn) * W) // Rn
    return np.array([float(arr[win == k].sum()) for k in range(W)])


def count_sign_changes(seq, tol=1e-12):
    """Count sign changes of a 1D array (ignoring entries within tol of 0).
    Also checks whether it is single-crossing (at most one crossing, from <=0 to >=0 in accuracy = -D)."""
    s = np.sign(np.where(np.abs(seq) <= tol, 0.0, seq))
    nz = s[s != 0]
    if len(nz) <= 1:
        return 0, True
    changes = int(np.sum(nz[1:] != nz[:-1]))
    # For accuracy response R = -D, "hurt early -> help late" means first nonzero <= 0 -> last nonzero >= 0
    hurt_to_help_only = (changes == 0) or (changes == 1 and nz[0] < 0 and nz[-1] > 0)
    return changes, hurt_to_help_only


def evaluate_cell(eta, W, beta, overlap, ratio, kappa_lo, kappa_hi, n_seeds=8,
                  w_obj=0.75, lam0=0.3, bump=0.3, seed_offset=0, compute_finite=True):
    """Evaluate exact response curves (infinitesimal -D(s) and finite window bumps)
    for given (overlap, ratio) averaged across n_seeds random non-commuting pairs."""
    Rn = len(eta)
    d_top = 10
    d = 2 * d_top
    rng = np.random.default_rng(SEED + seed_offset)

    # First compute exact shared-Hessian baseline (overlap=1, ratio=1) using same kappa spectrum & weights
    kappas = np.logspace(np.log10(kappa_lo), np.log10(kappa_hi), d_top)
    h_top = kappas * (1.0 - beta) / (eta[0] * Rn)
    h_bulk = np.linspace(0.05 * h_top[0], 0.10 * h_top[0], d_top)
    H_ref = np.diag(np.concatenate([h_top, h_bulk]))

    win_inf_list = []
    win_fin_list = []
    ref_inf_list = []
    u_peak_list = []
    u_peak_ref_list = []
    u_peak_lam01_list = []
    u_peak_lam05_list = []
    ov_meas_list = []
    comm_list = []
    sc_inf_ok = 0
    sc_fin_ok = 0
    max_fd_err = 0.0

    for s_idx in range(n_seeds):
        Ho, Hn, ov_meas, comm = build_hessian_pair(
            rng, d_top, ratio, overlap, kappa_lo, kappa_hi, eta[0], Rn, beta
        )
        # Task shift vector Delta = a - b with energy spread across top-d_top conflict directions
        # (equal c_i = h_{o,i} Delta_i^2 in top block, plus small slow component in bottom block
        # so the curve has a genuine early negative region and crossing, like Rot-5)
        delta_top = (1.0 / np.sqrt(h_top)) * rng.choice([-1.0, 1.0], size=d_top)
        delta_bulk = (0.35 / np.sqrt(h_bulk)) * rng.choice([-1.0, 1.0], size=d_top)
        a = np.concatenate([delta_top, delta_bulk])
        b = np.zeros(d)
        th0 = a.copy()  # start at old optimum

        lam_const = np.full(Rn, lam0)
        ph, obj = M2.two_task(Ho, a, Hn, b, lam_const, eta, w=w_obj, beta=beta)
        F_base, grads, _, _ = M2.grad_lam(ph, obj, th0)
        D = grads[0]  # dF/dlam_s
        resp_inf = -D  # accuracy response = -dF/dlam_s (positive = replay helps)
        wk_inf = window_sums(resp_inf, W)

        # Spot-check costate gradient against central difference on first seed
        if s_idx == 0 and overlap < 1.0:
            test_s = Rn // 2
            eps = 1e-6
            lp = lam_const.copy(); lp[test_s] += eps
            lm = lam_const.copy(); lm[test_s] -= eps
            ph_p, obj_p = M2.two_task(Ho, a, Hn, b, lp, eta, w=w_obj, beta=beta)
            ph_m, obj_m = M2.two_task(Ho, a, Hn, b, lm, eta, w=w_obj, beta=beta)
            fd = (obj_p(M2.simulate(ph_p, th0)[0]) - obj_m(M2.simulate(ph_m, th0)[0])) / (2.0 * eps)
            max_fd_err = max(max_fd_err, abs(fd - D[test_s]) / max(abs(D[test_s]), 1e-12))

        # Shared-Hessian reference with SAME a, b, th0
        ph_r, obj_r = M2.two_task(H_ref, a, H_ref, b, lam_const, eta, w=w_obj, beta=beta)
        _, grads_r, _, _ = M2.grad_lam(ph_r, obj_r, th0)
        resp_ref = -grads_r[0]
        wk_ref = window_sums(resp_ref, W)

        # Base-ratio monotonicity check (T6 Thm 6.3(d)): compare peak at lam0=0.1 vs lam0=0.5
        ph01, obj01 = M2.two_task(Ho, a, Hn, b, np.full(Rn, 0.1), eta, w=w_obj, beta=beta)
        _, g01, _, _ = M2.grad_lam(ph01, obj01, th0)
        ph05, obj05 = M2.two_task(Ho, a, Hn, b, np.full(Rn, 0.5), eta, w=w_obj, beta=beta)
        _, g05, _, _ = M2.grad_lam(ph05, obj05, th0)

        u_pk = float(np.argmax(resp_inf)) / (Rn - 1)
        u_pk_ref = float(np.argmax(resp_ref)) / (Rn - 1)
        u_pk_01 = float(np.argmax(-g01[0])) / (Rn - 1)
        u_pk_05 = float(np.argmax(-g05[0])) / (Rn - 1)

        _, ok_inf = count_sign_changes(wk_inf)
        sc_inf_ok += int(ok_inf)

        # Finite window bumps (+0.3 in window k, matching Table 5)
        if compute_finite:
            wk_fin = np.zeros(W)
            win_idx = (np.arange(Rn) * W) // Rn
            for k in range(W):
                lam_k = lam_const.copy()
                lam_k[win_idx == k] += bump
                ph_k, obj_k = M2.two_task(Ho, a, Hn, b, lam_k, eta, w=w_obj, beta=beta)
                F_k = obj_k(M2.simulate(ph_k, th0)[0])
                wk_fin[k] = F_base - F_k  # positive = replay helps
            _, ok_fin = count_sign_changes(wk_fin)
            sc_fin_ok += int(ok_fin)
            win_fin_list.append(wk_fin)

        win_inf_list.append(wk_inf)
        ref_inf_list.append(wk_ref)
        u_peak_list.append(u_pk)
        u_peak_ref_list.append(u_pk_ref)
        u_peak_lam01_list.append(u_pk_01)
        u_peak_lam05_list.append(u_pk_05)
        ov_meas_list.append(ov_meas)
        comm_list.append(comm)

    # Aggregate statistics across seeds
    wk_inf_arr = np.array(win_inf_list)
    wk_ref_arr = np.array(ref_inf_list)
    mean_wk_inf = wk_inf_arr.mean(axis=0)
    mean_wk_ref = wk_ref_arr.mean(axis=0)

    # Cosine similarity and Pearson r per seed vs shared-Hessian baseline
    cos_sims = [
        float((a_ @ b_) / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-30))
        for a_, b_ in zip(wk_inf_arr, wk_ref_arr)
    ]
    pearsons = [float(pearsonr(a_, b_)[0]) for a_, b_ in zip(wk_inf_arr, wk_ref_arr)]

    peak_win_inf = int(np.argmax(mean_wk_inf)) + 1
    peak_win_ref = int(np.argmax(mean_wk_ref)) + 1
    last_to_peak_inf = float(mean_wk_inf[-1] / np.max(mean_wk_inf)) if np.max(mean_wk_inf) > 0 else 0.0
    last_to_peak_ref = float(mean_wk_ref[-1] / np.max(mean_wk_ref)) if np.max(mean_wk_ref) > 0 else 0.0

    res = dict(
        beta=beta,
        overlap_target=overlap,
        overlap_measured=float(np.mean(ov_meas_list)),
        ratio_h_new_over_old=ratio,
        rel_commutator_mean=float(np.mean(comm_list)),
        peak_win_inf=peak_win_inf,
        peak_win_ref=peak_win_ref,
        peak_win_shift=peak_win_inf - peak_win_ref,
        u_peak_mean=float(np.mean(u_peak_list)),
        u_peak_sd=float(np.std(u_peak_list, ddof=1)) if n_seeds > 1 else 0.0,
        u_peak_ref_mean=float(np.mean(u_peak_ref_list)),
        u_peak_shift_mean=float(np.mean(np.array(u_peak_list) - np.array(u_peak_ref_list))),
        base_ratio_peak_shift_05_minus_01=float(np.mean(np.array(u_peak_lam05_list) - np.array(u_peak_lam01_list))),
        cosine_sim_vs_shared_mean=float(np.mean(cos_sims)),
        cosine_sim_vs_shared_min=float(np.min(cos_sims)),
        pearson_r_vs_shared_mean=float(np.mean(pearsons)),
        last_to_peak_inf=last_to_peak_inf,
        last_to_peak_ref=last_to_peak_ref,
        single_crossing_inf_rate=sc_inf_ok / n_seeds,
        mean_window_curve_inf=(mean_wk_inf / max(np.max(np.abs(mean_wk_inf)), 1e-30)).tolist(),
        mean_window_curve_ref=(mean_wk_ref / max(np.max(np.abs(mean_wk_ref)), 1e-30)).tolist(),
        max_costate_fd_err=max_fd_err,
    )
    if compute_finite:
        wk_fin_arr = np.array(win_fin_list)
        mean_wk_fin = wk_fin_arr.mean(axis=0)
        res["peak_win_fin"] = int(np.argmax(mean_wk_fin)) + 1
        res["last_to_peak_fin"] = float(mean_wk_fin[-1] / np.max(mean_wk_fin)) if np.max(mean_wk_fin) > 0 else 0.0
        res["single_crossing_fin_rate"] = sc_fin_ok / n_seeds
        res["mean_window_curve_fin"] = (mean_wk_fin / max(np.max(np.abs(mean_wk_fin)), 1e-30)).tolist()
    return res


def _run_cell_worker(args):
    eta, W, beta, ov, rat, kappa_lo, kappa_hi, n_seeds, seed_offset, do_fin = args
    return evaluate_cell(
        eta, W=W, beta=beta, overlap=ov, ratio=rat,
        kappa_lo=kappa_lo, kappa_hi=kappa_hi, n_seeds=n_seeds,
        seed_offset=seed_offset, compute_finite=do_fin,
    )


def main():
    t0 = time.time()
    # Exact Rot-5 harness schedule: R = 1200, cosine 0.01 -> 1e-4, 12 windows, kappa_eff in [50, 150]
    eta_rot5 = M.cosine(1200, hi=0.01, lo=1e-4)

    # 1. Main degradation grid at beta = 0.9:
    #    overlap in {1.0, 0.8, 0.5, 0.4, 0.2} x ratio h_new/h_old in {1.0, 1.7, 2.5, 3.7, 4.0}
    overlaps = [1.0, 0.8, 0.5, 0.4, 0.2]
    ratios = [1.0, 1.7, 2.5, 3.7, 4.0]
    tasks_b09 = []
    cell_id = 0
    for ov in overlaps:
        for rat in ratios:
            do_fin = (ov in (1.0, 0.5, 0.2)) and (rat in (1.0, 2.5, 4.0))
            tasks_b09.append((eta_rot5, 12, 0.9, ov, rat, 50.0, 150.0, 8, cell_id * 101, do_fin))
            cell_id += 1

    # 2. Old-dominant check (h_new / h_old < 1, i.e., h_old > h_new -> T6 Thm 6.3(c,d) opposite sign)
    tasks_old = []
    for ov in (1.0, 0.5):
        for rat in (0.5, 0.25):
            tasks_old.append((eta_rot5, 12, 0.9, ov, rat, 50.0, 150.0, 8, 5000 + cell_id * 101, False))
            cell_id += 1

    # 3. beta = 0.0 comparison slice
    tasks_b00 = []
    for ov in (1.0, 0.5, 0.2):
        for rat in (1.0, 2.5, 4.0):
            tasks_b00.append((eta_rot5, 12, 0.0, ov, rat, 50.0, 150.0, 8, 9000 + cell_id * 101, False))
            cell_id += 1

    with ProcessPoolExecutor(max_workers=4) as ex:
        all_res = list(ex.map(_run_cell_worker, tasks_b09 + tasks_old + tasks_b00))

    n1 = len(tasks_b09)
    n2 = len(tasks_old)
    grid_b09 = all_res[:n1]
    old_dom_b09 = all_res[n1:n1 + n2]
    grid_b00 = all_res[n1 + n2:]

    elapsed = time.time() - t0
    max_fd = max(r["max_costate_fd_err"] for r in all_res)

    out = dict(
        schedule=dict(name="rot5_cosine", R=1200, hi=0.01, lo=1e-4, W=12, kappa_band=[50.0, 150.0]),
        max_costate_fd_rel_err=max_fd,
        elapsed_seconds=elapsed,
        grid_beta09=grid_b09,
        old_dominant_beta09=old_dom_b09,
        grid_beta00=grid_b00,
    )

    (OUT_DIR / "momentum_diffH_results.json").write_text(json.dumps(out, indent=2))

    # Save clean CSV table for M6 plotting
    grid_fields = [
        "beta", "overlap_target", "overlap_measured", "ratio_h_new_over_old",
        "rel_commutator_mean", "peak_win_inf", "peak_win_ref", "peak_win_shift",
        "u_peak_mean", "u_peak_ref_mean", "u_peak_shift_mean",
        "base_ratio_peak_shift_05_minus_01", "cosine_sim_vs_shared_mean",
        "pearson_r_vs_shared_mean", "last_to_peak_inf", "last_to_peak_ref",
        "single_crossing_inf_rate",
    ]
    with open(OUT_DIR / "momentum_diffH_grid.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=grid_fields)
        wtr.writeheader()
        for r in all_res:
            wtr.writerow({k_: r[k_] for k_ in grid_fields})

    # Save representative 12-window curves CSV for plotting
    curve_rows = []
    for r in grid_b09:
        if r["overlap_target"] in (1.0, 0.5, 0.2) and r["ratio_h_new_over_old"] in (1.0, 2.5, 4.0):
            for k in range(12):
                curve_rows.append(dict(
                    beta=r["beta"],
                    overlap=r["overlap_target"],
                    ratio=r["ratio_h_new_over_old"],
                    window=k + 1,
                    resp_inf_norm=r["mean_window_curve_inf"][k],
                    resp_fin_norm=r["mean_window_curve_fin"][k],
                    resp_shared_ref_norm=r["mean_window_curve_ref"][k],
                ))
    with open(OUT_DIR / "momentum_diffH_curves.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(curve_rows)

    # Print crisp summary
    print(f"=== Corollary 4.1a: Momentum (beta=0.9) & Non-Shared Hessian (H_o != H_n), EXACT R=1200 ({elapsed:.1f}s) ===")
    print(f"Costate vs central-FD max rel error: {max_fd:.2e}")
    print("\nGraceful degradation grid (beta = 0.9, 12 windows, kappa_eff in [50, 150], base lam0 = 0.3):")
    print("  ov   ratio | comm  | pkW (ref) | u_peak (shift)  | cos_sim | pearson | W12/pk (ref) | SC_rate | base_shift(0.5-0.1)")
    for r in grid_b09:
        print(
            f"  {r['overlap_target']:.1f}   {r['ratio_h_new_over_old']:.1f}  | "
            f"{r['rel_commutator_mean']:.3f} | W{r['peak_win_inf']:2d} (W{r['peak_win_ref']:2d}) | "
            f"{r['u_peak_mean']:.3f} ({r['u_peak_shift_mean']:+.3f}) | "
            f" {r['cosine_sim_vs_shared_mean']:.3f}  |  {r['pearson_r_vs_shared_mean']:.3f}  | "
            f"{r['last_to_peak_inf']:.3f} ({r['last_to_peak_ref']:.3f}) |  {r['single_crossing_inf_rate']:.2f}   | "
            f"{r['base_ratio_peak_shift_05_minus_01']:+.4f}"
        )
    print("\nOld-dominant (h_new/h_old < 1, beta = 0.9):")
    for r in old_dom_b09:
        print(
            f"  {r['overlap_target']:.1f}   {r['ratio_h_new_over_old']:.2f} | "
            f"{r['rel_commutator_mean']:.3f} | W{r['peak_win_inf']:2d} (W{r['peak_win_ref']:2d}) | "
            f"{r['u_peak_mean']:.3f} ({r['u_peak_shift_mean']:+.3f}) | "
            f" {r['cosine_sim_vs_shared_mean']:.3f}  |  {r['pearson_r_vs_shared_mean']:.3f}  | "
            f"{r['last_to_peak_inf']:.3f} ({r['last_to_peak_ref']:.3f}) |  {r['single_crossing_inf_rate']:.2f}   | "
            f"{r['base_ratio_peak_shift_05_minus_01']:+.4f}"
        )
    print("\nbeta = 0.0 comparison slice:")
    for r in grid_b00:
        print(
            f"  {r['overlap_target']:.1f}   {r['ratio_h_new_over_old']:.1f}  | "
            f"{r['rel_commutator_mean']:.3f} | W{r['peak_win_inf']:2d} (W{r['peak_win_ref']:2d}) | "
            f"{r['u_peak_mean']:.3f} ({r['u_peak_shift_mean']:+.3f}) | "
            f" {r['cosine_sim_vs_shared_mean']:.3f}  |  {r['pearson_r_vs_shared_mean']:.3f}  | "
            f"{r['last_to_peak_inf']:.3f} ({r['last_to_peak_ref']:.3f}) |  {r['single_crossing_inf_rate']:.2f}   | "
            f"{r['base_ratio_peak_shift_05_minus_01']:+.4f}"
        )


if __name__ == "__main__":
    main()
