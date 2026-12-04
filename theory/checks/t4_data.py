"""Print the existing measured rows that T4.md compares with (no new runs).

Run from theory/:  python3 checks/t4_data.py
Reads records/results.tsv and experiments/held-out-amount/sweep-analysis.json.
"""
import csv
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "records")
ROWS = {
    # ROUND2-A-B-C fixed ratios, R = 1200 (benchmark column empty in the row)
    "r_369da90e7a05e6d5": "R2 fixed 0.2, 2%", "r_a46908769dcb4f05": "R2 fixed 0.7, 2%",
    "r_d55f6f9deef886cd": "R2 fixed 0.2, 10%", "r_cc5f4506d5e51e4a": "R2 fixed 0.7, 10%",
    # span post hoc, ramp levels E (amplitude 0.6), 5 seeds
    "r_d684ea2a24957273": "span E0.4 a0.6 2%", "r_af54eeea48dfed67": "span E0.5 a0.6 2%",
    "r_b09f07dc72e5202a": "span E0.6 a0.6 2%", "r_18ccc24dd7495811": "span E0.4 a0.6 10%",
    "r_5c73f878397111d5": "span E0.5 a0.6 10%", "r_25f3e06d2359041d": "span E0.6 a0.6 10%",
    "r_534b230560c9690b": "span E0.4 a1 2%", "r_a34b2eba6902ff02": "span E0.6 a1 2%",
    "r_751f8a4d6042058d": "span E0.4 a1 10%", "r_52321e0e42914b39": "span E0.6 a1 10%",
    # response_curve part 1 (2%): reference levels and window-5 effects
    "r_cf1915eb581708de": "p1 base 0.1 reference", "r_1011d8ef4dce8a4c": "p1 base 0.5 reference",
    "r_a3fa3ceb8b70ccfa": "p1 base 0.1 window5 minus ref", "r_89edc0bf68f927dc": "p1 base 0.5 window5 minus ref",
    "r_f3ec4e7eaf8b8206": "window5_budget_dependence",
    # held-out-amount confirmation: data-share ramp minus ramp
    "r_3f14d1090e7ade15": "data_share-ramp rot5 2%", "r_5291ce007a84665f": "data_share-ramp rot5 10%",
    "r_b1e83a4c46d7ad92": "data_share-ramp fashion5 2%", "r_8f1d99fa628ab274": "data_share-ramp fashion5 10%",
    # held-out-amount-sweep best-center rows
    "r_82e29da60d09f93c": "sweep rot5 10% best(3/5)-1/2", "r_03fa171fe21a4ac5": "sweep fashion5 10% best(3/5)-1/2",
    "r_d8ec9f058dad862b": "sweep rot5 2% best(1/2)", "r_c8e2253284df0c06": "sweep fashion5 2% best(1/2)",
}

with open(os.path.join(ROOT, "results.tsv")) as fh:
    rd = csv.DictReader(fh, delimiter="\t")
    got = {r["row_id"]: r for r in rd if r["row_id"] in ROWS}
for rid, lab in ROWS.items():
    r = got[rid]
    print(f"{rid}  {lab:34s} value={float(r['value']):9.3f}  delta={r['paired_delta'] or '-':>8.8s}  "
          f"CI=[{r['ci_low'][:7] or '-'}, {r['ci_high'][:7] or '-'}]  n={r['n_seeds']}")

sw = json.load(open(os.path.join(ROOT, "..", "experiments", "held-out-amount", "sweep-analysis.json")))
print("\nheld-out-amount-sweep mean final accuracy by ramp center c (5 design seeds):")
for c in sw["cells"]:
    if c["benchmark"] in ("rot5", "fashion5"):
        for met in ("final_average_accuracy", "stage_average_accuracy"):
            mm = c[met]["means"]
            print(f"  {c['benchmark']:8s} {c['buffer']:.2f} {met[:5]}: " +
                  "  ".join(f"{k}:{v:.3f}" for k, v in mm.items()))
