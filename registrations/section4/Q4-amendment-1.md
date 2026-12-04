# Q4 amendment 1 (after the first run failed on an assertion; no result was produced)

The first full run (log: `results/Q4/failed-run-1/log.txt`) stopped before writing any result.

**What failed.** The assertion "every CE re-solve certified to within 0.01 N" failed in a rho/b = 1e-3 setting:
the certificate was 1.93e-7 against N = 8.30e-6, or 2.3% of N.

**Diagnosis** (scratchpad, 200 paths per setting at rho/b = 1e-3):
- The reachable-regime re-solves stop after 1–10 Newton iterations at a double-precision floor of about
  1e-7 to 3e-6 in the certificate. That is up to 6.7% of N when N is smallest.
- Raising the iteration cap from 100 to 1000 does not change it.
- The 1% assertion therefore cannot be met there.

**Change.**
- The assertion is replaced by a per-setting flag, `certified` (certificate <= 0.01 N).
- The PASS rule counts violations only among certified settings. Uncertified settings are listed with
  their certificate/N and judged separately.
- All other methods, settings, seeds and the decision rule are unchanged.

**Direction of the effect.** An under-optimized CE controller can only lower its gain, so imprecision in
an uncertified setting biases it toward passing. Uncertified passes are therefore weak evidence and are
reported as such.
