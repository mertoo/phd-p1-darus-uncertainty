# Post hoc noise-injection check: protocol

Written on 30 Nov 2026, before any result was computed.

## Question

The primary conformal intervals cover about 93% of the clean ID test values at a nominal 90%. We attribute this to the added white noise in the surge and sway velocities of the calibration recordings (about 0.10 m/s), which the ID test recordings lack. The noise widens the calibration errors, and so the thresholds.

If this mechanism is right, adding white noise of the same level to the ID test targets should bring the coverage of the unchanged primary intervals back to about the nominal 90%, mainly in surge and sway.

*Edited for release on 22 Dec 2026: one background paragraph that referred to private correspondence was removed. The question, procedure, settings and interpretation rules are unchanged.*

## Data

Stored predictions only, from `experiments/eval/v3/<tag>/predictions_{cal,test}.npz`, for every row of `scripts/slurm/v3/eval_list.tsv`. Nothing is trained, refitted or tuned.

## Procedure

1. Build the primary 90% intervals exactly as in the manuscript:
   - per step and channel, from the stored calibration predictions;
   - functions `conformal_intervals` and `scaled_spread_intervals`, floor 1e-3, the same as `scripts/posthoc_clean_calibration.py`.
2. Compute ID test coverage with the stored, clean targets. This must reproduce the manuscript values, as a pipeline check.
3. Add independent Gaussian white noise to the ID test targets of surge (channel 0) and sway (channel 1), with the levels measured on the 9 calibration recordings by `scripts/check_measurement_noise.py`:
   - σ_u = 0.0990 m/s;
   - σ_v = 0.0989 m/s.
   Roll rate, yaw rate and roll angle are left unchanged. Recompute coverage with the same intervals.
4. Repeat step 3 for seeds 0–4 and report the mean and the range over seeds.

## Reported

For each tag:
- ID coverage, clean vs noise-injected, overall and per channel;
- the change in surge and sway.

Then a summary per construction (AR, EN, DN, GN-SCP), averaged over repeats and backbones.

## Fixed in advance

- **Noise levels:** fixed as above, not tuned.
- **Seeds:** 0–4.
- **Interpretation:**
  - If surge and sway coverage falls to within about 1 point of 90% while the other channels are unchanged, the mechanism is supported.
  - If it stays near 93% or overshoots below 88%, the mechanism is incomplete, and this will be reported as such.

## Limitations, stated in advance

- **Only target noise is reproduced.** The calibration recordings also carry noise in the surge and sway *inputs*, which changes the forecasts slightly. This check does not reproduce that part.
- **Noise is drawn independently per window element.** In a recording, overlapping windows share samples, so their noise would be shared. This leaves the expected coverage unchanged and affects only its variability across windows.
- **The result is descriptive.** It is a check of one mechanism, not a new evaluation.
