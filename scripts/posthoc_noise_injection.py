"""Post hoc noise-injection check.

Protocol: experiments/analysis/v3/posthoc_noise_injection/PROTOCOL.md (written before any result was computed).

Adds white noise at the calibration-recording level (sigma_u = 0.0990, sigma_v = 0.0989 m/s) to the clean ID test
targets of surge and sway, and recomputes the coverage of the unchanged primary 90% intervals. Reads stored
predictions only; nothing is trained or tuned. Light enough for one CPU core.

    PYTHONPATH=. python scripts/posthoc_noise_injection.py --out experiments/analysis/v3/posthoc_noise_injection
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from src.uncertainty.intervals import conformal_intervals, scaled_spread_intervals

LEVEL, VARIANT = 0.9, "horizon_channel"
SIGMA = {0: 0.0990, 1: 0.0989}          # surge u, sway v (m/s), mean over the 9 calibration recordings
SEEDS = range(5)
CHANNELS = ["u", "v", "p", "r", "phi"]
FAMILY = {"point": "AR-SCP", "ensemble": "EN-SCP", "mc_dropout": "DN-SCP", "gaussian": "GN-SCP"}


def load_npz(path):
    z = np.load(path)
    return {k: z[k].astype(np.float64) for k in z.files}


def intervals(method, cal, p):
    if method == "point":
        return conformal_intervals(cal["mean"], cal["y"], p["mean"], LEVEL, VARIANT)
    return scaled_spread_intervals(cal["mean"], cal["spread"], cal["y"], p["mean"], p["spread"], LEVEL, VARIANT,
                                   method, 1e-3)


def coverage(y, iv):
    inside = (y >= iv.lower) & (y <= iv.upper)
    return float(inside.mean()), inside.reshape(-1, inside.shape[-1]).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_list", default="scripts/slurm/v3/eval_list.tsv")
    ap.add_argument("--eval_dir", default="experiments/eval/v3")
    ap.add_argument("--out", default="experiments/analysis/v3/posthoc_noise_injection")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    tasks = pd.read_csv(a.eval_list, sep="\t", dtype=str, keep_default_na=False)
    for _, r in tasks.iterrows():
        ev = os.path.join(a.eval_dir, r.tag)
        if not os.path.exists(os.path.join(ev, "predictions_test.npz")):
            print(f"SKIP {r.tag}: no stored predictions", flush=True)
            continue
        cal, test = load_npz(f"{ev}/predictions_cal.npz"), load_npz(f"{ev}/predictions_test.npz")
        iv = intervals(r.method, cal, test)
        cov0, ch0 = coverage(test["y"], iv)
        covs, chs = [], []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            y = test["y"].copy()
            for c, sd in SIGMA.items():
                y[..., c] += rng.normal(0.0, sd, size=y[..., c].shape)
            cv, ch = coverage(y, iv)
            covs.append(cv)
            chs.append(ch)
        chs = np.array(chs)
        row = {"tag": r.tag, "method": r.method, "construction": FAMILY.get(r.method, r.method),
               "cov_clean": cov0, "cov_noisy_mean": float(np.mean(covs)),
               "cov_noisy_min": float(np.min(covs)), "cov_noisy_max": float(np.max(covs))}
        for i, c in enumerate(CHANNELS):
            row[f"{c}_clean"] = float(ch0[i])
            row[f"{c}_noisy"] = float(chs[:, i].mean())
        rows.append(row)
        print(f"{r.tag:24s} ID {cov0:.4f} -> {np.mean(covs):.4f}  u {ch0[0]:.3f}->{chs[:, 0].mean():.3f}  "
              f"v {ch0[1]:.3f}->{chs[:, 1].mean():.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "per_tag.csv"), index=False)
    cols = ["cov_clean", "cov_noisy_mean"] + [f"{c}_{k}" for c in CHANNELS for k in ("clean", "noisy")]
    summary = df.groupby("construction")[cols].mean().round(4)
    summary.to_csv(os.path.join(a.out, "summary.csv"))
    with open(os.path.join(a.out, "settings.json"), "w") as f:
        json.dump({"level": LEVEL, "variant": VARIANT, "sigma": SIGMA, "seeds": list(SEEDS),
                   "n_tags": len(df)}, f, indent=1)
    print(summary.to_string())


if __name__ == "__main__":
    main()
