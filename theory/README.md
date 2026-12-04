# Theory: replay schedules in a quadratic model

Proofs and numerical checks for Section 4 and Appendices A to C. Each statement carries a label: proved,
proved under an assumption, conjecture with numerical support, or failed (false as stated, with a
counterexample).

## Files

| File | Contents | Paper |
|---|---|---|
| `MODEL.md`, `model.py` | Model M: two tasks share a Hessian; each eigendirection is a heavy ball chasing the replay ratio | Sec. 4.1, App. A.1 to A.2 |
| `MODEL2.md`, `model2.py` | Model M2: different Hessians, finite buffers, task streams, minibatch noise | App. C |
| `T1.md` | Response kernel, peak law, single crossing, substitutes | Thms 4.1 to 4.3, Prop. 4.4 |
| `T2.md` | Back-loading: late, but not last; end-block optimum | Thm 4.5, App. A.6 |
| `T3.md` | Near-equivalence; how far the ramp is from the optimum | Thm 4.6, Remark A.11 |
| `T4.md` | Flat amount with a finite buffer | not in the paper |
| `T5.md` | Limit of feedback under minibatch noise | Thm 4.7, App. A.8 |
| `T6.md` | Different Hessians: replay changes curvature as well as the target | App. C |
| `pillars/C/THM.md` | Momentum in the kernel | Thm 4.5 (momentum), Conj. A.3 |
| `pillars/D/THM.md` | Peak law with a floor, momentum and a curvature spectrum | Thm 4.2, Remark A.2 |
| `pillars/E/THM.md` | Single crossing | Thm 4.3 / A.4 |
| `pillars/F/THM.md`, `pillars/H/THM.md` | Newest-task cost of heavy late replay; noise vs. persistence | App. D.1 |
| `THEOREMS.md` | Every result with its final label and its check; includes failed claims and results not in the paper | |
| `checks/`, `pillars/*/checks/` | Numerical checks of the statements in the files above, and data comparisons | App. B, D.1 |
| `numerics/` | Registered numerical studies Q1 to Q4 (`registrations/section4/Q*.md`) and their recorded results | App. B, Tables 9 to 11 |

## Running the checks

Run with numpy and scipy, from any directory:

```bash
python3 theory/checks/t1_check.py
```

```bash
python3 theory/pillars/D/checks/d1_floor.py
```

```bash
python3 theory/numerics/q2_counter.py --check
```

Most checks finish in seconds to a few minutes. `checks/t2_check.py` takes about 20 minutes and
`checks/t5_check.py` about 10 to 15 minutes. The registered studies Q1 to Q4 write to a results directory and skip
when `result.json` exists there. Pass a new directory to rerun one:

```bash
python3 theory/numerics/q1_peak.py /tmp/Q1
```

Some checks print `FAIL` lines on purpose. They test a claim that the source file labels as failed, and the
printed counterexample is the evidence for that label.

## Notes

- **Referenced files not included.** Statements, proofs and labels are as recorded in our research repository
  after an adversarial review of each file. `THEOREMS.md` and some proofs also cite those reviews
  (`review/`), Lean formalizations (`lean/`) and literature notes (`lit/`). Those files are not in this
  repository.
- **Section numbers.** "Section 4.x" inside these files refers to drafts of the paper; use `PAPER-MAP.md`
  for the published numbering.
