# Note on the registered CIFAR-100 prediction (does not change it)

Written 2026-11-18, after the registration (b9d3daf), from the experiment session's wave-1
summary of FINAL accuracies only. No response-curve result has been seen by this track.

**The registered prediction is unchanged.** Peak at window 9 of 10 (band 7 to 9), windows 1 to
5 near zero or negative, a sharp fall in window 10 to at most half the peak. The failure
criteria in PREDICTION.md stand as written and are the only ones that count.

**What the wave-1 numbers add.** The fp32 pipeline's CIFAR-100 runs sit 9 to 16 pp below the
published accuracies (Smart 54.45 vs 64.58, ramp 55.13 vs 63.84, union 46.06 vs 62.30). Forgetting
matches the paper for Smart and union, so the shortfall is mostly in *new-task* accuracy: the
current task is under-learned within its 500 updates.

In model M, under-learning the current task means its directions have a smaller effective kappa
(they do not equilibrate within the task). By T1 Cor 1(b), a smaller kappa moves the kernel peak
earlier, as the cube root of kappa. The calibration behind PREDICTION.md assumed CIFAR directions
learn at least as fully as MNIST's. If that is wrong, the risk is a peak in window 7 or 8 rather
than 9: inside the registered band, but off the point prediction. A peak at window 6 or earlier
would fail the prediction, and this note would be one candidate explanation, offered in advance
rather than after the fact.

**A second, separately checkable expectation.** On CIFAR-100 the ramp forgets less than the paper
reports (23.2 vs 29.4), while its final accuracy is close to Smart's. In model M, back-loaded
replay leaves fast directions old-biased at the end of the task: retention rises and newest-task
accuracy falls. The model therefore expects the ramp's newest-task accuracy to be below Smart's on
the same seeds, as the price of its lower forgetting. This is a qualitative expectation, not a
registered prediction, and it rests on one wave of runs.
