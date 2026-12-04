"""Pillar H: predictions for E2 (REGISTRATION-equivalence.md, large-batch discriminating test).
Run from theory/:   python3 pillars/H/checks/h_e2.py

Model: M + (N2) (THM.md sec. 1), exact moments (h_lib.moments). Nothing here is fitted to data.
Assumed (disclosed in THM.md sec. 5):
  * settings: Rotated-MNIST R = 1200, cosine 0.01 -> 1e-4, beta 0.9 (primary); CIFAR R = 1000, cosine
    0.1 -> 1e-4 (optional cell); fresh optimizer, theta_0 = old optimum ((Start): y_0 = 1, u_0 = 0);
  * aggregation (Agg) as in E1: sum over boundaries k = 1..4 of the one-boundary loss with w = k/(k+1);
  * conflict spectra: the six E1 spectra (equiv_design.SPECTRA), unchanged;
  * noise: Gaussian inputs, no label noise (sigma^2 = 0), iid mixture sampling with batch b;
  * the "bulk": N_b extra directions with Delta = 0 at curvature kappa_b. They carry no conflict but
    receive and return noise (the trace term). N_b is NOT identified by model M; it is scanned.
Outputs, per spectrum and bulk:
  A      = F_det(const) - F_det(ramp)                      (persistence part; b-independent; > 0: ramp better)
  B(b)   = noise(const; b) - noise(ramp; b), exact          (noise part of the ramp advantage)
  f      = B(200) / (A + B(200))                            (noise share of the advantage at b = 200)
  rho    = (A + B(1600)) / (A + B(200))                     (E2's statistic, in loss units)
  rho_B  = B(1600) / B(200)                                 (pure noise mechanism)
  N_b*   = bulk scan moved to h_repair.py (R8) after review (the old bisection found the pole of rho).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import h_lib as H  # noqa: E402
import model as m1  # noqa: E402

BETA = .9
SPECTRA = {  # copied verbatim from checks/equiv_design.py
    "single k=50": ([50.], [1.]),
    "single k=100": ([100.], [1.]),
    "single k=146": ([146.], [1.]),
    "log-unif [20,400] equal c": (list(np.geomspace(20, 400, 9)), [1.] * 9),
    "log-unif [2,2000] c~k^-1/2": (list(np.geomspace(2, 2000, 13)), list(np.geomspace(2, 2000, 13) ** -.5)),
    "two dirs k=(12,300) c=(1,3)": ([12., 300.], [1., 3.]),
}
WS = [k / (k + 1) for k in range(1, 5)]


def agg(spec, lam, eta, b):
    """(Agg): sum over w in WS of exact E[F]; returns (E, F_det)."""
    E, Fd = H.moments_ws(spec, lam, eta, b, WS, BETA)
    return E.sum(), Fd.sum()


def contrast(spec, lamA, lamB, eta, bs=(200., 1600.)):
    """Returns A (det part of E(lamB) - E(lamA)), and dict b -> noise part of E(lamB) - E(lamA)."""
    out = {}
    for b in bs:
        Ea, Fa = agg(spec, lamA, eta, b)
        Eb, Fb = agg(spec, lamB, eta, b)
        out[b] = (Eb - Fb) - (Ea - Fa)
        A = Fb - Fa
    return A, out, Fa


def summarize(spec, eta, R):
    ramp, const = m1.ramp(R), np.full(R, .5)
    A, Bn, Fr = contrast(spec, ramp, const, eta)
    B2, B16 = Bn[200.], Bn[1600.]
    f = B2 / (A + B2)
    rho = (A + B16) / (A + B2)
    noise_ramp = agg(spec, ramp, eta, 200.)[0] - Fr
    first = len(WS) * H.V1_kernel(spec, ramp, eta, BETA) / 200.     # leading-order noise, (Agg)
    return dict(A=A, B200=B2, B1600=B16, f=f, rho=rho, rhoB=B16 / B2 if B2 != 0 else np.nan,
                excess=noise_ramp / Fr, amp=noise_ramp / first)


def bulk_threshold(base, kb, eta, R, hi, target=.5):
    """NOT USED (review): it brackets the pole of rho, not a crossing; see h_repair.py (R7)-(R8).
    N_b at which rho crosses `target` (log bisection on [1, 1e8]); returns (N, summary) or (None, s)."""
    def at(N):
        return summarize(base.plus(H.bulk_spec(kb, N, R, hi)), eta, R)
    lo, hi_ = 1.0, 1e8
    if at(lo)["rho"] <= target or at(hi_)["rho"] > target:
        return None, at(hi_)
    for _ in range(60):
        mid = np.sqrt(lo * hi_)
        if at(mid)["rho"] > target:
            lo = mid
        else:
            hi_ = mid
    return hi_, at(hi_)


def main():
    for setting, S in [("Rotated-MNIST R=1200, cosine 0.01->1e-4", H.MNIST),
                       ("CIFAR-100 R=1000, cosine 0.1->1e-4", H.CIFAR)]:
        R, hi, lo = S["R"], S["hi"], S["lo"]
        eta = m1.cosine(R, hi, lo)
        print(f"\n===== {setting}, beta {BETA}, b = 200 vs 1600, (Agg) over w = 1/2..4/5")
        print("--- (i) no bulk (only the conflict directions carry noise)")
        print(f"{'spectrum':32s} {'A':>10s} {'B(200)':>10s} {'f(200)':>9s} {'rho_B':>7s} {'rho':>8s} {'noise/F (ramp,200)':>18s}")
        for name, (ks, cs) in SPECTRA.items():
            spec = H.kappa_spec(ks, cs, R, hi, BETA)
            s = summarize(spec, eta, R)
            print(f"{name:32s} {s['A']:10.3e} {s['B200']:10.3e} {s['f']:9.2e} {s['rhoB']:7.4f} {s['rho']:8.5f} {s['excess']:18.2e}")
        print("--- (ii) bulk scan: see h_repair.py (R7)-(R8). The former bisection here returned the POLE of rho")
        print("    (A + B(200) = 0), not a rho = 0.5 crossing; it was removed after the adversarial review.")
        # decomposition of B at a representative bulk
        print("--- (iii) leading-order parts of B (const minus ramp), log-unif [20,400], bulk kappa_b = 100, N_b = 1000")
        base = H.kappa_spec(*SPECTRA["log-unif [20,400] equal c"], R, hi, BETA)
        spec = base.plus(H.bulk_spec(100., 1000, R, hi))
        P = {}
        for nm, l in [("ramp", m1.ramp(R)), ("const", np.full(R, .5)), ("reversed", m1.ramp(R)[::-1].copy())]:
            P[nm] = H.V1_kernel(spec, l, eta, BETA, parts=True)[1]
        for part in ["mix", "cross", "track"]:
            print(f"   {part:6s}: const - ramp = {P['const'][part] - P['ramp'][part]:+.4e}; "
                  f"const - reversed = {P['const'][part] - P['reversed'][part]:+.4e}   (x 4 boundaries / b)")
        # E2 optional windows: base .3, +.3 in window j of 12 vs fixed .3
        print("--- (iv) window responses (loss decrease vs fixed 0.3; > 0 = helps), log-unif [20,400], bulk kb=100")
        for N in [0, 1000, 10000]:
            spec = base.plus(H.bulk_spec(100., N, R, hi)) if N else base
            fixed = np.full(R, .3)
            row = []
            for j in [1, 9, 11]:
                lw = m1.window(R, 12, j, fixed, .3)
                A, Bn, _ = contrast(spec, lw, fixed, eta)
                row.append((j, A, Bn[200.], Bn[1600.]))
            print(f"   N_b = {N:5d}: " + "; ".join(f"window {j}: det {A:+.3e}, noise b200 {b2:+.3e}, b1600 {b16:+.3e}"
                                                   for j, A, b2, b16 in row))


if __name__ == "__main__":
    main()
