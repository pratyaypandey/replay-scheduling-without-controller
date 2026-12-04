"""Pillar F, candidate (4): does the finite buffer carry the newest-task cost of heavy late replay?
Exact formula (Thm F4) for the isotropic T4 model with the actual span schedules, averaged over Gaussian buffers.
Run from theory/: python3 pillars/F/checks/f_buffer.py   (about 1 min)

Per buffer eigenvalue mu_k the direction is the commuting model with h_n = h0, h_o = h0 mu_k, start y0 = 1:
   E[L_new | mu] = (h0 d/2) sum_k [ Y_k^2 + (nu/mu_k) Psi_k^2 ],  E[L_old | mu] - sigma^2/2 = (h0 d/2) sum_k [ (1-Y_k)^2 + (nu/mu_k) Psi_k^2 ].
Contrasts are arm minus the span-0.6 ramp at the same mean, per direction (divided by p), in units of h0 d / 2.
"""
import numpy as np
import f_lib as F

rng = np.random.default_rng(20261118)
p = 100
ARMS = [("late", .4, .4), ("late", .4, .5), ("late", .5, .4), ("late", .5, .5), ("ramp", .5, 1.), ("ramp", .6, 1.)]


def losses(lams, h0, mus, nu):
    Y = F.sim(lams, h0, h0 * mus, 1.)
    P = F.sim(lams, h0, h0 * mus, 0.)
    noise = np.where(mus > 0, nu / np.where(mus > 0, mus, 1.), 0.) * P ** 2
    return (Y ** 2 + noise).sum(1) / p, ((1 - Y) ** 2 + noise).sum(1) / p


def table(kappa0, c, mlist, nbuf=12):
    h0 = F.kappa_to_h(kappa0)
    lams, refs = [], []
    for a in ARMS:
        lams.append(F.arm_sched(*a)); refs.append(F.span_ramp(a[1], .6))
    L = np.array(lams + refs)
    out = {}
    for m_ in list(mlist) + ["inf"]:
        acc_n, acc_o = 0., 0.
        reps = 1 if m_ == "inf" else nbuf
        for _ in range(reps):
            if m_ == "inf":
                mus, nu = np.ones(p), 0.
            else:
                Z = rng.standard_normal((m_, p))
                ev = np.linalg.eigvalsh(Z.T @ Z / m_)
                mus = np.where(ev > 1e-10, ev, 0.); nu = c / m_
            ln, lo = losses(L, h0, mus, nu)
            acc_n = acc_n + ln / reps; acc_o = acc_o + lo / reps
        k = len(ARMS)
        out[m_] = (acc_n[:k] - acc_n[k:], acc_o[:k] - acc_o[k:])
    return out


print("Newest-loss contrast (arm - ref) per direction, units h0 d/2;  m = inf is model M (Ghat = I, nu = 0).")
print("Data (DIAGNOSIS-span F1): newest drop at 10% / at 2% = 1.15, 1.18, 1.20, 1.03 for the four late arms, and the late arms")
print("lose 4.5x more newest than M predicts relative to the ramps.")
for kappa0 in (30., 120.):
    for c in (0., 5.):
        T = table(kappa0, c, (5, 10, 20, 50, 100, 200, 500, 2000))
        print(f"\n kappa0 = h0 eta0 R/(1-beta) = {kappa0:g}, sigma^2/(h0 d) = {c:g}, p = {p}")
        print("   m     " + " ".join(f"{F.arm_name(*a):>15s}" for a in ARMS) + "   (newest; old in brackets for late_E0.5_s0.5)")
        for m_, (dn, do) in T.items():
            print(f"   {str(m_):5s} " + " ".join(f"{x:+15.4f}" for x in dn) + f"   [{do[3]:+.4f}]")
        print("   ratio newest contrast C(5m)/C(m), late arms:")
        for m_ in (10, 20, 100):
            if m_ in T and 5 * m_ in T:
                print(f"     m={m_:4d} -> {5*m_:4d}: " + " ".join(f"{T[5*m_][0][j]/T[m_][0][j]:+7.2f}" for j in range(4)))
        dn_inf = T["inf"][0]
        print("   late/ramp newest-cost ratio, late_E0.5_s0.4 / ramp_E0.5_a1: " +
              ", ".join(f"m={m_}: {T[m_][0][2]/T[m_][0][4]:+.2f}" for m_ in (10, 50, 200, 2000, "inf")))
