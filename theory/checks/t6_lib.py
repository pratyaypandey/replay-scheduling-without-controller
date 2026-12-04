"""Library for T6 (different Hessians). See theory/T6.md.

General model (d dims, Hessians H_o, H_n symmetric PSD, optima a, b):
    g_t = lam_t H_o (theta_t - a) + (1 - lam_t) H_n (theta_t - b)
    v_{t+1} = beta v_t + g_t ;  theta_{t+1} = theta_t - eta_t v_{t+1}
    F = w L_old(theta_R) + (1 - w) L_new(theta_R)
"""
import numpy as np


def grad_mix(theta, lam, Ho, Hn, a, b):
    return lam * Ho @ (theta - a) + (1 - lam) * Hn @ (theta - b)


def q_of(theta, Ho, Hn, a, b):
    """q(theta) = grad L_old - grad L_new = d g / d lam."""
    return Ho @ (theta - a) - Hn @ (theta - b)


def simulate(lam, eta, Ho, Hn, a, b, th0, v0=None, beta=.9):
    """Returns (thetas (R+1,d), vs (R+1,d))."""
    R, d = len(eta), len(a)
    th = np.zeros((R + 1, d)); v = np.zeros((R + 1, d))
    th[0] = th0
    if v0 is not None:
        v[0] = v0
    for t in range(R):
        v[t + 1] = beta * v[t] + grad_mix(th[t], lam[t], Ho, Hn, a, b)
        th[t + 1] = th[t] - eta[t] * v[t + 1]
    return th, v


def Fobj(theta, Ho, Hn, a, b, w):
    return .5 * w * (theta - a) @ Ho @ (theta - a) + .5 * (1 - w) * (theta - b) @ Hn @ (theta - b)


def gradF(theta, Ho, Hn, a, b, w):
    return w * Ho @ (theta - a) + (1 - w) * Hn @ (theta - b)


def costates(lam, eta, Ho, Hn, beta, pR):
    """Backward costate p_t = A_t^T p_{t+1}, p_R = (pR, 0). Returns P (R+1, 2d):
    P[t] = costate after step t-1, i.e. row vector e^T Phi(R, t). Then row (g_R^T) [I 0] Phi(R, s+1) = P[s+1]."""
    R, d = len(eta), len(pR)
    P = np.zeros((R + 1, 2 * d))
    P[R, :d] = pR
    for t in range(R - 1, -1, -1):
        Ht = lam[t] * Ho + (1 - lam[t]) * Hn
        px, pv = P[t + 1, :d], P[t + 1, d:]
        # A_t = [[I - eta H, -eta beta I],[H, beta I]];  A^T p = [(I - eta H) px + H pv, -eta beta px + beta pv]
        P[t, :d] = px - eta[t] * Ht @ px + Ht @ pv
        P[t, d:] = -eta[t] * beta * px + beta * pv
    return P


def rowP(P, s, eta, d):
    """row vector  g_R^T P_lam(s) = g_R^T [I 0] Phi(R, s+1) [eta_s I; -I]  (d,)"""
    return eta[s] * P[s + 1, :d] - P[s + 1, d:]


def kernel(lam, eta, Ho, Hn, a, b, th0, v0=None, beta=.9, w=.5, mu=.5):
    """Exact D(s) = dF/dlam_s and its three-term split (Thm 6.1).
    Returns dict with D, DT0, DX, DC (D = DT0 + DX + DC)."""
    R, d = len(eta), len(a)
    th, _ = simulate(lam, eta, Ho, Hn, a, b, th0, v0, beta)
    gR = gradF(th[R], Ho, Hn, a, b, w)
    Hmu = mu * Ho + (1 - mu) * Hn
    dH = Ho - Hn
    Delta = a - b
    mmu = (1 - mu) * a + mu * b
    P = costates(lam, eta, Ho, Hn, beta, gR)
    Pref = costates(np.full(R, mu), eta, Ho, Hn, beta, gR)
    D = np.zeros(R); DT = np.zeros(R); DT0 = np.zeros(R); DC = np.zeros(R)
    for s in range(R):
        r = rowP(P, s, eta, d)
        r0 = rowP(Pref, s, eta, d)
        q = q_of(th[s], Ho, Hn, a, b)
        D[s] = -r @ q
        DT[s] = r @ (Hmu @ Delta)
        DC[s] = -r @ (dH @ (th[s] - mmu))
        DT0[s] = r0 @ (Hmu @ Delta)
    return dict(D=D, DT=DT, DT0=DT0, DX=DT - DT0, DC=DC, th=th, gR=gR)


def propagator_theta(lam, eta, Ho, Hn, beta, s, t):
    """d x d matrix P_lam(t <- s) = [I 0] Phi(t, s+1) [eta_s I; -I] (effect on theta_t of a unit
    impulse e added to the gradient at step s is -P(t<-s) e). t > s."""
    d = Ho.shape[0]
    Z = np.vstack([eta[s] * np.eye(d), -np.eye(d)])
    for u in range(s + 1, t):
        Hu = lam[u] * Ho + (1 - lam[u]) * Hn
        A = np.block([[np.eye(d) - eta[u] * Hu, -eta[u] * beta * np.eye(d)], [Hu, beta * np.eye(d)]])
        Z = A @ Z
    return Z[:d]


# ---------------- scalar (commuting, normalized) tools ----------------
def scalar_sim(lam, eta, ho, hn, y0=1.0, u0=0.0, beta=.9):
    """normalized y = (theta - b)/Delta; u_{t+1} = beta u + h_t y - lam h_o, h_t = hn + lam (ho - hn)."""
    y, u = float(y0), float(u0)
    ys = np.empty(len(eta) + 1); ys[0] = y
    for t in range(len(eta)):
        u = beta * u + (hn + lam[t] * (ho - hn)) * y - lam[t] * ho
        y = y - eta[t] * u
        ys[t + 1] = y
    return ys


def scalar_kernel(lam, eta, ho, hn, y0=1.0, u0=0.0, beta=.9):
    """Gt(s) = d y_R / d lam_s = m_s P_lam(s), m_s = ho (1 - y_s) + hn y_s (Thm 6.1, commuting)."""
    ys = scalar_sim(lam, eta, ho, hn, y0, u0, beta)
    R = len(eta)
    out = np.zeros(R); Pk = np.zeros(R)
    px, pu = 1.0, 0.0
    for t in range(R - 1, -1, -1):
        Pk[t] = eta[t] * px - pu
        ht = hn + lam[t] * (ho - hn)
        px, pu = px * (1 - eta[t] * ht) + pu * ht, -px * eta[t] * beta + pu * beta
    mm = ho * (1 - ys[:R]) + hn * ys[:R]
    return mm * Pk, mm, Pk, ys


def ystar(ho, hn, w):
    return w * ho / (w * ho + (1 - w) * hn)


def U_peak(kappa):
    """T1 peak: unique root u of pi t (1 + t^2) = kappa, t = tan(pi u / 2)."""
    t = np.roots([1, 0, 1, -kappa / np.pi])
    t = t[np.abs(t.imag) < 1e-9].real.max()
    return 2 / np.pi * np.arctan(t)


def tau(u):
    return u / 2 + np.sin(np.pi * u) / (2 * np.pi)


def peak_general(kappa_lam, psi, n=200001):
    """Root(s) of  Q(u) = kappa_lam / (1 - psi exp(-kappa_lam tau(u)))  =  pi t (1 + t^2)  (Thm 6.3).
    Returns array of sign-change locations of Q - L on a fine grid (refined by bisection)."""
    def f(u):
        t = np.tan(np.pi * u / 2)
        return kappa_lam / (1 - psi * np.exp(-kappa_lam * tau(u))) - np.pi * t * (1 + t * t)
    u = np.linspace(0, 1 - 1e-9, n)
    fu = f(u)
    idx = np.where(np.sign(fu[:-1]) != np.sign(fu[1:]))[0]
    roots = []
    for i in idx:
        lo, hi = u[i], u[i + 1]
        for _ in range(80):
            mid = .5 * (lo + hi)
            if np.sign(f(mid)) == np.sign(f(lo)):
                lo = mid
            else:
                hi = mid
        roots.append(.5 * (lo + hi))
    return np.array(roots)
