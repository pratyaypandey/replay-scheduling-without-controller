"""Numerical checks for T5 (theory/T5.md): value of feedback in replay scheduling under noise.
Run from theory/:   python3 checks/t5_check.py        (about 10-15 minutes)
Prints every number quoted in T5.md.  Seeds are fixed."""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from t5_lib import *

ok = True
B_BATCH = 200
SETTINGS = {"MNIST": (1200, .01), "CIFAR": (500, .1)}


def flag(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def free_opt(P, B):
    """Minimum-norm minimizer of E over {sum lam = B} (no box)."""
    A, sc, R = P.A, np.sqrt(P.c), P.R
    lam = np.full(R, B / R)
    Q = np.eye(R) - 1. / R
    Mw = (sc[:, None] * A) @ Q @ (sc[:, None] * A).T
    yv = -np.linalg.pinv(Mw, rcond=1e-10, hermitian=True) @ (sc * P.resid(lam))
    return lam + Q @ (A.T @ (sc * yv))


T0 = time.time()
# ==========================================================================================
print("== Part 1: T5-1 exact LQ identity (no box; budget pathwise; additive noise) ==")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    B = R / 2
    for ks, cs, w in (([10, 300], [1., 2.], .7), ([3, 30, 300], [1., 1., 1.], .8)):
        P = Problem(eta, ks, cs, 1., w)
        lamf = free_opt(P, B)
        s2 = 100. / B_BATCH / P.c
        Pi = projectors(P)
        T, U, N = T_U_N(P, Pi, s2)
        Pn = 3000 if R == 500 else 1500
        sim = Sim(P, s2, B, Pn, seed=11)
        Fo, _ = sim.run(OpenLoop(lamf, boxed=False)); c1 = sim.check
        Fc, _ = sim.run(LQ(lamf, boxed=False)); c2 = sim.check
        g, se = paired(Fo, Fc)
        Ef = P.E(lamf)
        print(f"{name} kappa={ks} w={w}: E_free*={Ef:.2e} T={T:.4e} U={U:.4e} N={N:.4e} (N/T={N / T:.4f})")
        print(f"   E F(open loop)={Fo.mean():.4e}+-{Fo.std() / np.sqrt(Pn):.1e} (theory {Ef + T:.4e});"
              f" E F(LQ feedback)={Fc.mean():.4e}+-{Fc.std() / np.sqrt(Pn):.1e} (theory {Ef + U:.4e})")
        print(f"   gain={g:.4e}+-{se:.1e}, N={N:.4e}, (gain-N)/SE={(g - N) / se:+.2f};"
              f" kernel bookkeeping vs dynamics max err {max(c1, c2):.1e}")
        flag(f"{name} k={len(ks)} gain = N within 3 SE", abs(g - N) <= 3 * se)
        flag(f"{name} k={len(ks)} closed-loop mean = E_free*+U within 3 SE",
             abs(Fc.mean() - Ef - U) <= 3 * Fc.std() / np.sqrt(Pn) + 1e-12)
        flag(f"{name} k={len(ks)} eq.(2) kernel representation", max(c1, c2) < 1e-10)

# ==========================================================================================
print("\n== Part 2: T5-2 / T5-3 with box + pathwise budget: strong feedback policies vs bounds ==")
print("columns: noise scale sigma^2 (s2_i = sigma^2/(b c_i), b=200); E*_box; T; N (T5-2); N_clair (T5-3, certified);"
      "\n gain of LQ-active and CE-box (+-1 SE, paired); ratio gain/min(N, N_clair); max |violation| in SE units")
SPECTRA = {
    "A single k=100 w=2/3": ([100], [1.], [1.], 2 / 3),
    "B single k=1000 w=1/2": ([1000], [1.], [1.], .5),
    "C k=(3,30,300) w=.8": ([3, 30, 300], [1., 1., 1.], [1., 1., 1.], .8),
    "D 9 dirs signed mix w=.7": (list(np.geomspace(1, 1000, 9)),
                                 list(np.random.default_rng(5).uniform(.1, 3, 9)),
                                 list(np.random.default_rng(6).uniform(0, 1.2, 9)), .7),
}
rows = []
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    B = R / 2
    Pn = 300 if R == 1200 else 500
    for sname, (ks, cs, y0, w) in SPECTRA.items():
        P = Problem(eta, ks, cs, y0, w)
        lam_star, Estar, gap = solve(P, B)
        E_lo = Estar - gap                     # certified lower bracket of E*_box
        Pi = projectors(P)
        PiF = projectors(P, mask=(lam_star > 1e-6) & (lam_star < 1 - 1e-6))
        print(f"{name} {sname}: free coordinates of lam* = {int(np.sum((lam_star > 1e-6) & (lam_star < 1 - 1e-6)))} of {R};"
              f" solver FW gap {gap:.1e}")
        for sig2 in (1., 1e2, 1e4):
            s2 = sig2 / B_BATCH / P.c
            T, U, N = T_U_N(P, Pi, s2)
            NF = T_U_N(P, PiF, s2)[2]
            sim = Sim(P, s2, B, Pn, seed=23)
            Fo, _ = sim.run(OpenLoop(lam_star))
            Fl, _ = sim.run(LQ(lam_star, boxed=True))
            do_ce = (sig2 >= 1e2) and (R == 500 or sname.startswith("C"))
            if do_ce:
                res = list(range(0, R - 2, R // 20))
                Fb, _ = sim.run(LQ(lam_star, boxed=True, resolve=res, qp_iters=150))
            # clairvoyant bound: E min_K F(.; xi) via one box QP per path (certified lower value)
            rng = np.random.default_rng(23)
            eta_tot = np.zeros((Pn, len(P.c)))
            for t in range(R):
                eta_tot += P.A[:, t] * (rng.standard_normal((Pn, len(P.c))) * np.sqrt(s2))
            x0 = (P.free - P.w)[None, :] + eta_tot
            _, val, fg = box_qp_rows(x0, P.A, P.c, np.full(Pn, B), iters=250,
                                     lam0=np.tile(lam_star, (Pn, 1)))
            clair_lo = val - np.maximum(fg, 0)
            OLv = Estar + T
            N_bound = OLv - E_lo - U          # = N + (Estar - E_lo): T5-2 with certified E*
            N_clair = OLv - clair_lo.mean()
            N_clair_se = clair_lo.std(ddof=1) / np.sqrt(Pn)
            gl, sel = paired(Fo, Fl)
            out = f"{name:5s} {sname:26s} s^2={sig2:7.0e} E*={Estar:.3e} T={T:.3e} N={N_bound:.3e} Ncl={N_clair:.3e}+-{N_clair_se:.0e}"
            out += f" | LQ {gl:+.3e}+-{sel:.0e}"
            bmin = min(N_bound, N_clair + 2 * N_clair_se)
            viol = (gl - N_bound) / sel
            if do_ce:
                gb, seb = paired(Fo, Fb)
                out += f" CE {gb:+.3e}+-{seb:.0e}"
                viol = max(viol, (gb - N_bound) / seb)
                best = max(gl, gb)
            else:
                best = gl
            out += f" | ratio {best / bmin:.2f} | N_F={NF:.3e} LQ/N_F={gl / NF if NF > 0 else float('nan'):.2f}"
            print(out)
            rows.append((name, sname, sig2, N_bound, N_clair, best, viol))
            flag(f"   gain <= N (T5-2) within 3 SE", viol <= 3, f"(max (gain-N)/SE = {viol:+.2f})")
print(f"[time {time.time() - T0:.0f}s]")

# ==========================================================================================
print("\n== Part 3: mixture (Bernoulli batch composition) noise, Var = lam(1-lam)/b, lam-dependent ==")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    B = R / 2
    P = Problem(eta, [3, 30, 300], [1., 1., 1.], 1., .8)
    lam_star, Estar, gap = solve(P, B)
    Pi = projectors(P)
    s2 = np.zeros(3)
    T, Uw, _ = T_U_N(P, Pi, s2, lam=lam_star, b=B_BATCH)
    # T5-2(b): gain <= OL value - E*_lo - U_min, with U_min = within-noise uncorrectable (here 0)
    Nb = Estar + T - (Estar - gap) - Uw
    sim = Sim(P, s2, B, 2000 if R == 500 else 800, seed=31, mixture=True)
    Fo, _ = sim.run(OpenLoop(lam_star))
    Fl, _ = sim.run(LQ(lam_star, boxed=True))
    g, se = paired(Fo, Fl)
    print(f"{name}: T_mix(lam*)={T:.3e} (E(0)={P.E(np.zeros(R)):.3e}), bound={Nb:.3e}, LQ-active gain={g:.3e}+-{se:.0e}")
    flag(f"{name} mixture: gain <= bound within 3 SE", g <= Nb + 3 * se)

# ==========================================================================================
print("\n== Part 4: unknown parameters (N2): I = value of information, identify-then-commit policy ==")


def run_unknown(eta, kap_pair, w, B, sig2, Pn, m_explore, seed):  # noqa: C901
    """Single direction, kappa ~ uniform on kap_pair (prior). Full-state observation.
    Policies: (a) best open loop under the prior; (b) oracle: tuned open loop per kappa;
    (c) identify-then-commit: prior plan for m steps, least-squares estimate of h from the observed
    transitions u_{t+1} - beta u_t = h (y_t - lam_t - xi_t), pick the nearer kappa, re-solve the box
    problem for the remaining budget from the current state, then follow that plan."""
    R = len(eta)
    Pp = Problem(eta, list(kap_pair), [.5, .5], 1., w)      # prior-averaged objective
    lam_pr, E_pr, _ = solve(Pp, B)
    Ps = [Problem(eta, [k], 1., 1., w) for k in kap_pair]
    sols = [solve(Pk, B) for Pk in Ps]
    I = E_pr - np.mean([s[1] for s in sols])
    rng = np.random.default_rng(seed)
    out = {"I": I, "OL": [], "oracle": [], "itc": [], "correct": []}
    for j, Pk in enumerate(Ps):
        s2 = np.array([sig2 / B_BATCH])
        sim = Sim(Pk, s2, B, Pn, seed=seed + j)
        Fo, _ = sim.run(OpenLoop(lam_pr))
        Fr, _ = sim.run(OpenLoop(sols[j][0]))
        # identify-then-commit: dedicated loop (needs the raw state)
        h = Pk.hs[0]
        r2 = np.random.default_rng(seed + j)
        y = np.ones(Pn); u = np.zeros(Pn); Bt = np.full(Pn, float(B))
        num = np.zeros(Pn); den = np.zeros(Pn)
        lamp = None
        x_true = np.full(Pn, Pk.free[0] - w)
        for t in range(R):
            if t < m_explore:
                lam = np.full(Pn, lam_pr[t])
            else:
                if t == m_explore:
                    hhat = num / den
                    h0, h1 = Ps[0].hs[0], Ps[1].hs[0]
                    pick = np.where(np.abs(hhat - h0) < np.abs(hhat - h1), 0, 1)
                    out["correct"].append(np.mean(pick == j))
                    # predicted terminal residual under the picked model, from the observed state
                    xh = np.zeros(Pn); lamp = np.zeros((Pn, R - t))
                    for q in (0, 1):
                        sel = pick == q
                        if not sel.any():
                            continue
                        hq = Ps[q].hs[0]
                        yy, uu = y[sel].copy(), u[sel].copy()
                        for s in range(t, R):
                            uu = .9 * uu + hq * yy
                            yy = yy - eta[s] * uu
                        xh[sel] = yy - w
                        Gq = Ps[q].A[:, t:]
                        lq, _, _ = box_qp_rows(xh[sel][:, None], Gq, np.ones(1), Bt[sel], iters=300,
                                               lam0=np.tile(sols[q][0][t:], (sel.sum(), 1)))
                        lamp[sel] = lq
                lam = lamp[:, 0]
                lamp = lamp[:, 1:]
            n_left = R - t
            lam = np.clip(lam, np.maximum(0, Bt - (n_left - 1)), np.minimum(1, Bt))
            if n_left == 1:
                lam = Bt.copy()
            xi = r2.standard_normal(Pn) * np.sqrt(s2[0])
            du = h * (y - lam - xi)
            num += du * (y - lam); den += (y - lam) ** 2
            u = .9 * u + du
            y = y - eta[t] * u
            x_true += Pk.A[0, t] * (lam + xi)
            Bt = Bt - lam
        Fi = .5 * (y - w) ** 2
        out["OL"].append(Fo); out["oracle"].append(Fr); out["itc"].append(Fi)
    for kk in ("OL", "oracle", "itc"):
        out[kk] = np.concatenate(out[kk])
    # N averaged over the prior
    Nbar = np.mean([T_U_N(Pk, projectors(Pk), np.array([sig2 / B_BATCH]))[2] for Pk in Ps])
    return out, Nbar


for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    for kp, w, bf in (((30, 300), 2 / 3, .5), ((10, 300), .9, .25), ((50, 146), .9, .2)):
        for sig2 in (1., 1e4):
            o, Nbar = run_unknown(eta, kp, w, bf * R, sig2, 300, 20, seed=41)
            g_or, se_or = paired(o["OL"], o["oracle"])
            g_itc, se_itc = paired(o["OL"], o["itc"])
            print(f"{name} kappa in {kp} w={w:.2f} B/R={bf} s^2={sig2:.0e}: I={o['I']:.3e}, Nbar={Nbar:.2e}, "
                  f"oracle-OL gain={g_or:.3e}+-{se_or:.0e}, identify-then-commit gain={g_itc:.3e}+-{se_itc:.0e}"
                  f" ({g_itc / (o['I'] + Nbar):.2f} of I+N), id. correct={np.mean(o['correct']):.3f}")
            flag("   gain <= I + Nbar within 3 SE", g_itc <= o["I"] + Nbar + 3 * se_itc)
print(f"[time {time.time() - T0:.0f}s]")

# ==========================================================================================
print("\n== Part 5: N at harness settings (Fisher = Hessian noise, rho = 1, b = 200) ==")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    line = []
    for k in (1, 10, 50, 100, 146, 300, 1000, 1e4):
        G = m.G(eta, m.kappa_to_h(k, hi, R))
        line.append(f"k={k:g}: {np.sum(G[:R - 2] ** 2) / (2 * B_BATCH):.2e}")
    print(f"{name} per-direction N_dir = sum_(t<=R-3) G(t)^2/(2b) [nats, x rho]: " + ", ".join(line))
    # universal bound: N <= (rho/2b) sum_t min(k, R-t-2) sup_h G_h(t)^2 over stable h
    kmax = 2 * (1 + .9) * R / (1 - .9) * .999
    supG2 = np.zeros(R)
    for k in np.geomspace(1e-2, kmax, 600):
        supG2 = np.maximum(supG2, m.G(eta, m.kappa_to_h(k, hi, R)) ** 2)
    rk = np.maximum(R - np.arange(R) - 2, 0)
    for keff in (1, 10, 100, R):
        X = np.sum(np.minimum(keff, rk) * supG2)
        print(f"   spectrum-free bound, k_eff={keff:5d}: N <= rho * {X / (2 * B_BATCH):.3e} nats")

print("\n== Part 6: loss-to-accuracy slope (two calibration contrasts) and N in pp ==")
R = 1200
eta = m.cosine(R)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "schedulers"))
from fractions import Fraction
import ramp as rs


def span_ramp(E, a):
    return np.array([float(x) for x in rs.ramp_ratios(Fraction(str(E)), R, Fraction(str(a)))])


def late(E, s):
    split = int(R * s)
    return np.r_[np.zeros(split), np.full(R - split, E / (1 - s))]


WS = (1 / 2, 2 / 3, 3 / 4, 4 / 5)


def sum_dE(lam, ref, k):
    return sum(Problem(eta, [k], 1., 1., w).E(lam) - Problem(eta, [k], 1., 1., w).E(ref) for w in WS)


obs = {"late_E0.5_s0.5 - ramp_E0.5 (2%)": (-1.540, late(.5, .5), span_ramp(.5, .6)),
       "late_E0.5_s0.5 - ramp_E0.5 (10%)": (-2.880, late(.5, .5), span_ramp(.5, .6)),
       "ramp_E0.6 - ramp_E0.4 (2%)": (+0.122, span_ramp(.6, .6), span_ramp(.4, .6)),
       "ramp_E0.6 - ramp_E0.4 (10%)": (+0.296, span_ramp(.6, .6), span_ramp(.4, .6))}
slopes = []
for lab, (dacc, lam, ref) in obs.items():
    dE = [sum_dE(lam, ref, k) for k in (50, 100, 146)]
    sl = [abs(dacc) / abs(d) for d in dE]
    slopes += sl
    print(f"{lab:36s} obs {dacc:+.3f} pp, model sum dE/c (k=50,100,146) = " + ",".join(f"{d:+.4f}" for d in dE)
          + "  slope |pp|/|dE/c| = " + ",".join(f"{s:.1f}" for s in sl))
smax = max(slopes)
for k in (50, 100, 146):
    G = m.G(eta, m.kappa_to_h(k, .01, R))
    Nc = np.sum(G[:R - 2] ** 2) / (2 * B_BATCH)       # N / c per (rho/c), per boundary
    for rc in (.1, 1., 3.):
        print(f"k={k}: rho/c={rc:3.1f}: N/c per boundary = {rc * Nc:.2e}; 4 boundaries x max slope "
              f"{smax:.1f} -> {4 * rc * Nc * smax:.2e} pp")

print(f"\n[time {time.time() - T0:.0f}s]")
print("\nALL CHECKS PASS" if ok else "\nSOME CHECK FAILED")
