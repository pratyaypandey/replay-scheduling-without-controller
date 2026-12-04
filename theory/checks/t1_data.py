"""T1 versus existing MNIST response-curve rows in records/results.tsv.
Run from theory/: python3 checks/t1_data.py
Reads only records/results.tsv (rows of response_curve/main and response_curve/followup/part1)."""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import model as m

TSV = os.path.join(os.path.dirname(__file__), "..", "..", "records", "results.tsv")
rows = list(csv.DictReader(open(TSV), delimiter="\t"))


def curve(exp, prefix, mem, n):
    out = []
    for k in range(1, n + 1):
        arm = f"{prefix}window_{k:02d}"
        r = [x for x in rows if x["experiment"] == exp and x["arm"] == arm and x["memory"] == mem
             and x["metric"] == "average" and x["paired_delta"] != ""]
        assert len(r) == 1, (arm, mem, len(r))
        r = r[0]
        out.append((float(r["value"]), float(r["ci_low"]), float(r["ci_high"]), r["row_id"]))
    return out


curves = {
    "main b0.3 2% (12 win)": curve("response_curve/main", "", "0.02", 12),
    "main b0.3 10% (12 win)": curve("response_curve/main", "", "0.1", 12),
    "part1 b0.1 2% (6 win)": curve("response_curve/followup/part1", "p1_b0.1_", "0.02", 6),
    "part1 b0.5 2% (6 win)": curve("response_curve/followup/part1", "p1_b0.5_", "0.02", 6),
}

print("Measured accuracy responses (pp), mean [95% CI], row ids:")
for k, c in curves.items():
    print(f"  {k}: " + ", ".join(f"{v:+.3f}" for v, *_ in c))
    print("     rows: " + " ".join(r for *_, r in c))

# (i) sign pattern (Prop B): at most one sign change, from 'hurts' (negative) to 'helps' (positive)
print("\n(i) Prop B sign pattern: <= 1 change, negative before positive")
for k, c in curves.items():
    means = np.array([v for v, *_ in c])
    sig = [(-1 if hi < 0 else (1 if lo > 0 else 0)) for v, lo, hi, _ in c]
    s = np.sign(means)
    ch = np.count_nonzero(np.diff(s[s != 0]))
    sig_nz = [x for x in sig if x != 0]
    ch_sig = np.count_nonzero(np.diff(sig_nz))
    order = all(not (a > 0 and b < 0) for a, b in zip(sig_nz, sig_nz[1:]))
    print(f"  {k}: sign changes of means = {ch}; of CI-resolved signs {sig} = {ch_sig}; "
          f"never helps-then-hurts (CI-resolved) = {order}")

# (ii) Prop C: response nonincreasing in base level, window by window (6-window partition)
b1 = np.array([v for v, *_ in curves["part1 b0.1 2% (6 win)"]])
b5 = np.array([v for v, *_ in curves["part1 b0.5 2% (6 win)"]])
b3_12 = np.array([v for v, *_ in curves["main b0.3 2% (12 win)"]])
b3 = b3_12.reshape(6, 2).sum(1)  # first-order additivity: a 1/6 window = two adjacent 1/12 windows
print("\n(ii) Prop C: response decreases with base level (2%, 6 windows)")
print("  b0.1:", np.round(b1, 3))
print("  b0.3 (sum of adjacent 1/12 windows, separate experiment, approximation):", np.round(b3, 3))
print("  b0.5:", np.round(b5, 3))
print(f"  b0.1 > b0.5 in {np.sum(b1 > b5)}/6 windows; b0.1 > b0.3 in {np.sum(b1 > b3)}/6; b0.3 > b0.5 in {np.sum(b3 > b5)}/6")

# (iii) peak location with the single kappa calibrated on main 2% (1 constant, 12 points)
print("\n(iii) Peak window: single-direction kernel, kappa calibrated so that main 2% peaks at window 10/12")
eta = m.cosine(1200, .01, 1e-4)
ks = [k for k in np.geomspace(5, 2000, 600) if m.windows(m.G(eta, m.kappa_to_h(k, .01, 1200)), 12).argmax() == 9]
print(f"  calibrated kappa range: [{ks[0]:.1f}, {ks[-1]:.1f}]  (fitted: 1 constant, 12 data points; only argmax used)")
for k in (ks[0], ks[len(ks) // 2], ks[-1]):
    G = m.G(eta, m.kappa_to_h(k, .01, 1200))
    w12, w6 = m.windows(G, 12), m.windows(G, 6)
    print(f"  kappa={k:6.1f}: model 12-window shape {np.round(w12 / w12.max(), 2)}; 6-window peak = {w6.argmax() + 1}")
for k, c in curves.items():
    means = np.array([v for v, *_ in c])
    print(f"  measured peak {k}: window {means.argmax() + 1} of {len(means)}")

# (iv) shape agreement for the positive part (windows after the sign change), single kappa
print("\n(iv) Late-window shape, single kappa (no amplitude fit beyond normalizing to the peak)")
for k, c in curves.items():
    means = np.array([v for v, *_ in c])
    W = len(means)
    best = None
    for kap in (ks[0], ks[len(ks) // 2], ks[-1]):
        G = m.windows(m.G(eta, m.kappa_to_h(kap, .01, 1200)), W)
        pred = G / G.max() * means.max()
        late = slice(W // 2, W)
        err = np.sqrt(np.mean((pred[late] - means[late]) ** 2))
        print(f"  {k} kappa={kap:6.1f}: late-half RMS error {err:.3f} pp; predicted {np.round(pred[late], 3)} vs {np.round(means[late], 3)}")

# (v) additivity: model predicts accuracy interaction <= 0 (sub-additive) when G >= 0
r = [x for x in rows if x["experiment"] == "response_curve/main/additivity" and x["metric"] == "average"][0]
print(f"\n(v) Additivity (windows 2+11): measured interaction {float(r['value']):+.3f} "
      f"[{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}] ({r['row_id']}); model sign: <= 0.")
G = m.G(eta, m.kappa_to_h(ks[len(ks) // 2], .01, 1200))
d2 = m.window(1200, 12, 1, np.zeros(1200)); d11 = m.window(1200, 12, 10, np.zeros(1200))
print(f"  single-kappa model: interaction / (window-11 first-order term) ~ (G.d2)/(2 r) -- G.d2 = {G @ d2:.2e}, G.d11 = {G @ d11:.2e}"
      " -> essentially zero because the window-2 kernel mass is ~0.")
