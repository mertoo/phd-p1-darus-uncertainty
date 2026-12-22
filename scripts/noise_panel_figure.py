"""Appendix panel: a noisy and a clean recording side by side.

Top row: surge u and sway v over 120 s of one calibration recording (added noise) and one ID-test recording
(clean). Bottom: autocorrelation of the first differences of u and v for both recordings. White noise added to a
smooth signal gives a lag-1 value near -0.5; a smooth signal without noise gives a value near +1.

The two recordings are picked by rule, not by eye: the calibration and ID-test recordings whose u noise estimate
(from experiments/analysis/v3/noise_check.csv) is closest to the median of their role.

    PYTHONPATH=$PWD python scripts/noise_panel_figure.py [--data data/processed/darus]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def acf(x, nlags):
    x = x - x.mean()
    den = float(x @ x)
    return np.array([1.0] + [float(x[:-k] @ x[k:]) / den for k in range(1, nlags + 1)])


def pick(nc, role):
    g = nc[nc.role == role]
    return g.iloc[(g.u_sigma - g.u_sigma.median()).abs().argsort().iloc[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed/darus"))
    ap.add_argument("--noise", type=Path, default=Path("experiments/analysis/v3/noise_check.csv"))
    ap.add_argument("--out", type=Path, default=Path("experiments/analysis/v3/noise_panel"))
    ap.add_argument("--t0", type=int, default=60, help="start of the shown segment, s")
    ap.add_argument("--len", type=int, default=120, help="length of the shown segment, s")
    a = ap.parse_args()

    nc = pd.read_csv(a.noise)
    files = {p.name: p for p in a.data.rglob("*.csv")}
    rec = {"Calibration recording (added noise)": pick(nc, "calibration"),
           "ID-test recording (clean)": pick(nc, "ID test")}

    fig, ax = plt.subplots(3, 2, figsize=(7.2, 6.4), constrained_layout=True)
    colors = {"u": "#1f5fa8", "v": "#c45a1a"}
    rows = []
    for j, (title, r) in enumerate(rec.items()):
        df = pd.read_csv(files[r.file])
        seg = df.iloc[a.t0:a.t0 + a.len]
        t = np.arange(len(seg))
        for i, (c, lab) in enumerate((("u", r"$u$ (m s$^{-1}$)"), ("v", r"$v$ (m s$^{-1}$)"))):
            ax[i, j].plot(t, seg[c].to_numpy(), color=colors[c], lw=0.9)
            ax[i, j].set_ylabel(lab)
            ax[i, j].text(0.02, 0.95, rf"$\hat\sigma$ = {r[c + '_sigma']:.3f} m s$^{{-1}}$",
                          transform=ax[i, j].transAxes, va="top", fontsize=8)
        ax[0, j].set_title(f"{title}\n{r.file.removesuffix('.csv')}", fontsize=9)
        ax[1, j].set_xlabel("time in segment (s)")
        lags = np.arange(11)
        for c in ("u", "v"):
            rho = acf(np.diff(df[c].to_numpy()), 10)
            ax[2, j].plot(lags, rho, "o-", ms=3, lw=0.9, color=colors[c], label=c)
            rows.append({"recording": r.file, "role": r.role, "channel": c, "sigma": r[c + "_sigma"],
                         "rho1_first_diff": rho[1]})
        ax[2, j].axhline(-0.5, color="0.4", ls=":", lw=0.8)
        ax[2, j].axhline(0, color="0.7", lw=0.6)
        ax[2, j].set_ylim(-0.75, 1.05)
        ax[2, j].set_xlabel("lag (s)")
        ax[2, j].set_ylabel("ACF of first differences")
        ax[2, j].legend(fontsize=8, frameon=False, loc="lower right", ncol=2)

    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "noise_panel.pdf")
    fig.savefig(a.out / "noise_panel.png", dpi=200)
    pd.DataFrame(rows).to_csv(a.out / "noise_panel_values.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
