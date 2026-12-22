"""Fig. 1 (concept of the study), drawn from the stored outputs instead of hand-placed shapes.

(a) Simulated vessel: inputs and recorded motion. The vessel drawing is left out here and placed from the
    dataset schematic (Fig. 3) in a vector editor, so both figures show the same vessel.
(b) One ID-test window of the single LSTM, repeat 0: 30-s history, observed future, point forecast and 90%
    AR-SCP interval for one channel.
(c) The calibration errors |y - mu| of the same forecaster at one forecast step and channel, with the conformal
    half-width q that the interval in (b) uses at that step.
(d) Per-recording mean surge velocity of the ID and OOD test recordings: the question of the study.

    PYTHONPATH=$PWD python experiments/concept_figure.py [--channel phi] [--window 60283] [--step 15]

Writes experiments/results/figures/concept_figure.{pdf,png} and concept_figure_values.json.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from src.analysis.rebuild import EvalDir  # noqa: E402

CH = ["u", "v", "p", "r", "phi"]
CH_NAME = {"u": "surge velocity $u$ (m/s)", "v": "sway velocity $v$ (m/s)", "p": "roll rate $p$ (rad/s)",
           "r": "yaw rate $r$ (rad/s)", "phi": "roll angle $\\phi$ (rad)"}
CH_UNIT = {"u": "m/s", "v": "m/s", "p": "rad/s", "r": "rad/s", "phi": "rad"}
# colours of Fig. 2 and Fig. 3 (dataset figures) and of the AR-SCP construction in the result figures
C_ID, C_OOD, C_HIST, C_AR, C_TXT = "#6f9fd8", "#7b2d3f", "#8a8f96", "#0072B2", "#121211"


def set_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Liberation Sans", "Nimbus Sans", "Helvetica", "FreeSans", "DejaVu Sans") if f in names), "sans-serif")
    plt.rcParams.update({"font.family": family, "font.size": 7, "axes.linewidth": 0.6, "axes.edgecolor": C_TXT,
                         "axes.labelcolor": C_TXT, "xtick.color": C_TXT, "ytick.color": C_TXT,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                         "mathtext.rm": family, "mathtext.it": f"{family}:italic"})
    return family


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=7.5, fontweight="bold", color=C_TXT, pad=4)


def strip(ax, x, y, color, rng):
    ax.scatter(x, y + rng.uniform(-0.12, 0.12, len(x)), s=9, color=color, edgecolor=C_TXT, linewidth=0.3, zorder=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", default="experiments/eval/v3")
    ap.add_argument("--data", default="data/processed/darus")
    ap.add_argument("--tag", default="lstm_single_rep0")
    ap.add_argument("--channel", default="phi", choices=CH)
    ap.add_argument("--window", type=int, default=60283)
    ap.add_argument("--step", type=int, default=15, help="forecast step (1..30) shown in panel (c)")
    ap.add_argument("--out", default="experiments/results/figures")
    a = ap.parse_args()
    family = set_style()

    ed = EvalDir(os.path.join(a.eval_root, a.tag))
    wid = a.window
    win = ed.windows("test").iloc[wid]
    rec = pd.read_csv(os.path.join(a.data, "patrol_ship_routine/test", win.recording))
    start, c = int(win.start_row), CH.index(a.channel)
    iv = ed.interval("test", "conformal", "horizon_channel", 0.9)
    te, cal = ed.arrays("test"), ed.arrays(ed.cal_split)
    k = a.step - 1
    err = np.abs(cal["y"][:, k, c] - cal["mean"][:, k, c])
    q = float((iv.upper[wid, k, c] - iv.lower[wid, k, c]) / 2)

    def means(sub):
        return np.array([pd.read_csv(f)["u"].mean() for f in sorted(glob.glob(os.path.join(a.data, sub, "*.csv")))])
    u_id, u_ood = means("patrol_ship_routine/test"), means("patrol_ship_ood/test")

    fig = plt.figure(figsize=(7.2, 2.05))
    gs = fig.add_gridspec(1, 4, left=0.005, right=0.985, bottom=0.2, top=0.86, wspace=0.34,
                          width_ratios=[1.3, 1.1, 0.95, 0.95])
    rng = np.random.default_rng(1)

    # (a) vessel: title only; the vessel drawing with its input and target labels is placed in VectorCraft
    ax = fig.add_subplot(gs[0])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    title(ax, "(a) Simulated vessel")

    # (b) example window
    ax = fig.add_subplot(gs[1])
    title(ax, "(b) Forecast with interval")
    t = np.arange(1, te["y"].shape[1] + 1)
    hist = rec[a.channel].to_numpy()[start:start + 30]
    ax.fill_between(t, iv.lower[wid, :, c], iv.upper[wid, :, c], color=C_AR, alpha=0.18, lw=0)
    ax.plot(np.arange(-29, 1), hist, color=C_HIST, lw=1.0)
    ax.plot(t, te["y"][wid, :, c], color=C_TXT, lw=0.9, ls=(0, (2.5, 1.5)))
    ax.plot(t, te["mean"][wid, :, c], color=C_AR, lw=1.2)
    ax.axvline(0.5, color="0.6", lw=0.6)
    ax.set_xlim(-29, 30)
    ax.set_xticks([-29, 0, 30])
    ax.set_xticklabels(["$-$30 s", "now", "+30 s"])
    ax.set_ylabel(CH_NAME[a.channel], fontsize=6.5)
    d_lo = min(hist.min(), iv.lower[wid, :, c].min())
    d_hi = max(hist.max(), iv.upper[wid, :, c].max())
    ax.set_ylim(d_lo - 0.22 * (d_hi - d_lo), d_hi + 0.2 * (d_hi - d_lo))
    lo, hi = ax.get_ylim()
    ax.text(-14.5, hi - 0.03 * (hi - lo), "history", ha="center", va="top", fontsize=6.5, color=C_HIST)
    ax.text(15.5, hi - 0.03 * (hi - lo), "forecast", ha="center", va="top", fontsize=6.5, color=C_AR)
    ax.text(29.5, iv.lower[wid, 20:, c].min() - 0.03 * (hi - lo), "90% interval", ha="right", va="top",
            fontsize=6, color=C_AR)
    ax.text(-28, lo + 0.04 * (hi - lo), "dashed: observed", ha="left", va="bottom", fontsize=6, color=C_TXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (c) calibration errors and q
    ax = fig.add_subplot(gs[2])
    title(ax, "(c) Calibration")
    hi_x = np.quantile(err, 0.995)
    ax.hist(err[err <= hi_x], bins=40, color="#b0becd", edgecolor="white", linewidth=0.3)
    ax.axvline(q, color="#b0302e", lw=1.1)
    ytop = ax.get_ylim()[1]
    ax.text(q, ytop * 0.97, f" $q$ = {q:.3f} {CH_UNIT[a.channel]}\n 90% of errors\n below $q$", ha="left", va="top",
            fontsize=6.2, color="#b0302e", linespacing=1.25)
    ax.set_xlabel(f"forecast error $|y-\\mu|$ at +{a.step} s ({CH_UNIT[a.channel]})", fontsize=6.5)
    ax.set_yticks([])
    ax.set_ylabel("calibration windows", fontsize=6.5)
    ax.text(0.98, 0.34, "interval =\nforecast $\\pm$ $q$", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.2, color=C_TXT, linespacing=1.2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    # (d) the question
    ax = fig.add_subplot(gs[3])
    title(ax, "(d) Does coverage hold?")
    strip(ax, u_id, np.full(len(u_id), 1.0), C_ID, rng)
    strip(ax, u_ood, np.full(len(u_ood), 0.0), C_OOD, rng)
    ax.set_ylim(-0.45, 1.95)
    ax.set_yticks([])
    x0, x1 = min(u_id.min(), u_ood.min()), max(u_id.max(), u_ood.max())
    ax.set_xlim(x0 - 0.6, x1 + 0.45 * (x1 - x0))
    xr = ax.get_xlim()[1]
    ax.text(u_id.min(), 1.32, f"ID test ({len(u_id)}): routine", ha="left", va="bottom", fontsize=6.2, color=C_ID)
    ax.text(u_ood.max(), 0.32, f"OOD test ({len(u_ood)}): faster,\nmore variable steering", ha="right", va="bottom",
            fontsize=6.2, color=C_OOD, linespacing=1.15)
    ax.text(xr, 1.0, "90%", ha="right", va="center", fontsize=8, fontweight="bold", color=C_ID)
    ax.text(xr, 0.0, "?", ha="right", va="center", fontsize=12, fontweight="bold", color=C_OOD)
    ax.text(xr, 1.75, "coverage", ha="right", va="center", fontsize=6.2, color=C_TXT)
    ax.set_xlabel("mean surge velocity $u$ (m/s)", fontsize=6.5)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)

    # arrows in the gaps between panels, at mid-height (positions from the laid-out axes)
    axs = fig.axes
    for left, right in ((axs[0], axs[1]), (axs[1], axs[2]), (axs[2], axs[3])):
        pl, pr = left.get_position(), right.get_position()
        xa = pl.x1 - 0.035 if left is axs[0] else pl.x1 + 0.012
        fig.patches.append(FancyArrowPatch((xa, 0.53), (xa + 0.018, 0.53), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=8, lw=1.0, color="0.55"))

    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "concept_figure.pdf"))
    fig.savefig(os.path.join(a.out, "concept_figure.png"), dpi=250)
    vals = {"tag": a.tag, "window_id": int(wid), "recording": win.recording, "start_row": start,
            "channel": a.channel, "step": a.step, "q": q, "coverage_of_q_on_cal": float((err <= q).mean()),
            "n_cal_windows": int(err.size), "n_id": int(len(u_id)), "n_ood": int(len(u_ood)), "font": family}
    json.dump(vals, open(os.path.join(a.out, "concept_figure_values.json"), "w"), indent=1)
    print(json.dumps(vals))


if __name__ == "__main__":
    main()
