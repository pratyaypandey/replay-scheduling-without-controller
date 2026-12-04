"""Draft T1 kernel used for the registered CIFAR-100 prediction (PREDICTION.md).

Model: one eigen-direction of curvature h, heavy-ball SGD (PyTorch convention)
    v_{t+1} = beta v_t + g_t,  x_{t+1} = x_t - eta_t v_{t+1},  g_t = h x_t + c_t,
with v_0 = 0 at task start (the CIFAR runner builds a fresh optimizer per task).
K[s] = -d x_R / d c_s: how much an impulse added to the gradient at step s moves
the final iterate. Raising the replay ratio at step s adds an impulse proportional
to the (constant, shared-Hessian) old-minus-new gradient gap, so the first-order
response of the final loss to a replay window is proportional to the window sum
of K (sign fixed by where the final iterate sits; see REPORT.md).
"""
import numpy as np


def sched(R, hi, lo=1e-4):
    r = np.arange(R)
    return lo + .5 * (hi - lo) * (1 + np.cos(np.pi * r / (R - 1)))


def kernel(eta, h, beta=.9):
    R = len(eta)
    K = np.zeros(R)
    px, pv = 1.0, 0.0  # d x_R / d (x_t, v_t), run backwards
    for t in range(R - 1, -1, -1):
        K[t] = eta[t] * px - pv
        px, pv = px * (1 - eta[t] * h) + pv * h, -px * eta[t] * beta + pv * beta
    return K


def windows(K, W):
    return np.array([c.sum() for c in np.array_split(K, W)])


def kappa_to_h(kappa, hi, R, beta=.9):
    """kappa = h * eta0 * R / (1 - beta): curvature times total effective step."""
    return kappa * (1 - beta) / (hi * R)


if __name__ == "__main__":
    meas = np.array([-.146, -.074, -.018, .014, .018, .044, .116, .184, .234, .406, .304, .136])
    print("MNIST measured windows 1..12 (2%, normalized):", np.round(meas / meas.max(), 2))
    etaM = sched(1200, .01)
    ok = [k for k in np.geomspace(10, 1000, 401)
          if windows(kernel(etaM, kappa_to_h(k, .01, 1200)), 12).argmax() == 9]
    lo_k, hi_k = ok[0], ok[-1]
    print(f"kappa_M giving MNIST peak at window 10 of 12: [{lo_k:.1f}, {hi_k:.1f}]")
    for k in (lo_k, 100, hi_k):
        w = windows(kernel(etaM, kappa_to_h(k, .01, 1200)), 12)
        print(f"  MNIST model kappa={k:6.1f}", np.round(w / w.max(), 2))
    etaC = sched(1000, .1)
    for lab, c in [("a per-step h*eta0 invariant", 1.0),
                   ("b sqrt(eta*wd) BN scaling", np.sqrt(10)),
                   ("c same h, lr x10", 10.0)]:
        for kM in (lo_k, 100, hi_k):
            kC = kM / 1200 * 1000 * c
            w = windows(kernel(etaC, kappa_to_h(kC, .1, 1000)), 10)
            print(f"{lab:28s} kapM={kM:6.1f} kapC={kC:7.1f} peak={w.argmax() + 1}", np.round(w / w.max(), 2))
