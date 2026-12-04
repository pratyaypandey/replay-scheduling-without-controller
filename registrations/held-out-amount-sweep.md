# Stage 1 headroom sweep (exploratory gate)

Written before any sweep run. Serves O2 and O4.

Question: does the best ramp center per cell beat the published ramp?

- Arm `ramp_center`: ratio_r = clip(c + 0.6 (r/1199 - 1/2), 0, 1), cumulative half-up
  counts, no replay in task zero. c = 1/2 is the published 0.2-to-0.8 ramp and gives
  counts identical to the `linear` arm in every task (unit check passed).
- c in {0.3, 0.4, 0.5, 0.6, 0.7}. No clipping occurs in that range.
- Cells: Rot-5 2% and 10%, split FashionMNIST 2% and 10%, Het-10 2%, Perm-5 2%.
  Cosine learning rate, 1200 updates per task, final and stage-averaged accuracy.
- Seeds: the five confirm-h04 seeds, now DESIGN in `seeds/registry.json`.
- 150 runs. The c = 1/2 runs repeat confirm-h04 `linear` runs and must match them
  within 1e-9.

Report per cell the center with the highest mean final accuracy and its paired
difference from c = 1/2, 95% Student t interval, df 4.

Gate: continue to stage 2 only if the best center beats c = 1/2 by at least 0.3
points mean final accuracy in at least two cells. Otherwise record "no headroom for
amount adaptation" in `results/REFUTED.md` and stop. The best center is chosen on
these seeds, so its lead is biased upward; the gate is a necessary condition only.
