"""Independent recomputation of the data-range table (Table 2), the operating-condition shift (Fig. 2a-c) and the
over-coverage figure (Fig. 6) of the paper, for validation only. Output names keep the numbering of an earlier draft
(table1, fig1, fig5).

    python -m scripts.validate_supervisor_assets --out experiments/analysis/v3/supervisor_checks

Writes:
  table1_recomputed.csv       mean, SD, min, max per channel and set (all samples), negative-wind counts
  table1_check.csv            recomputed vs. printed values of Table 1 (only with --tex: the manuscript source)
  fig1_per_recording.csv      per-recording mean u, mean n, SD of delta_l (Fig. 1a-c)
  fig1_recomputed.pdf         the same quantities plotted for visual comparison with the published figure
  fig5_values.csv             values behind Fig. 5a (coverage minus nominal) and 5b (per-channel coverage)
  fig5_recomputed.pdf         the same values plotted for visual comparison with the published figure
Reads only the deposit files and stored post hoc / bootstrap outputs.
"""

import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE = "data/processed/darus"
SETS = {"train": "patrol_ship_routine/train", "test": "patrol_ship_routine/test", "ood": "patrol_ship_ood/test"}
CHANNELS = ["n", "deltal", "deltar", "Vw", "u", "v", "p", "r", "phi"]
TEX_ROW = {"n": "Shaft speed", "deltal": "Azimuth, left", "deltar": "Azimuth, right", "Vw": "Wind speed",
           "u": "Surge velocity", "v": "Sway velocity", "p": "Roll rate", "r": "Yaw rate", "phi": "Roll angle"}
LPP, G = 51.5, 9.81


def load(split):
    files = sorted(glob.glob(os.path.join(BASE, SETS[split], "*.csv")))
    return {os.path.basename(f): pd.read_csv(f) for f in files}


def table1(recs):
    rows = []
    for split, d in recs.items():
        allx = pd.concat(d.values())
        for c in CHANNELS:
            x = allx[c].to_numpy()
            rows.append(dict(split=split, channel=c, n_rec=len(d), mean=x.mean(), sd_pop=x.std(ddof=0), sd_sample=x.std(ddof=1),
                             min=x.min(), max=x.max()))
        rows.append(dict(split=split, channel="Vw<0 count", n_rec=len(d), mean=float((allx["Vw"] < 0).sum())))
        ang = np.degrees(np.arctan2(allx["alpha_y"], allx["alpha_x"]))
        rows.append(dict(split=split, channel="wind angle", n_rec=len(d), min=ang.min(), max=ang.max(),
                         mean=float(np.sqrt(allx["alpha_x"] ** 2 + allx["alpha_y"] ** 2).mean())))
    return pd.DataFrame(rows)


def parse_table1(tex_path):
    """Printed mean (SD) [min, max] per channel and set from the Table 1 tabular in the manuscript."""
    tex = open(tex_path).read()
    block = tex[tex.index("\\label{tab:data-ranges}"):tex.index("\\end{tabular}", tex.index("\\label{tab:data-ranges}"))]
    out = []
    for c, name in TEX_ROW.items():
        line = next(ln for ln in block.splitlines() if ln.strip().startswith(name))
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", line.replace("$-$", "-").split("&", 3)[3])]
        for k, split in enumerate(("train", "test", "ood")):
            m, sd, lo, hi = nums[4 * k:4 * k + 4]
            out.append(dict(split=split, channel=c, mean_p=m, sd_p=sd, min_p=lo, max_p=hi,
                            decimals=max(len(t.split(".")[1]) if "." in t else 0
                                         for t in re.findall(r"-?\d+\.?\d*", line.split("&", 3)[3]))))
    return pd.DataFrame(out)


def check_table1(rec, printed):
    r = rec[rec.channel.isin(CHANNELS)].merge(printed, on=["split", "channel"])
    rows = []
    for _, x in r.iterrows():
        tol = 0.5 * 10 ** (-x.decimals) + 1e-12
        rows.append(dict(split=x.split, channel=x.channel,
                         mean_ok=abs(x["mean"] - x.mean_p) <= tol, sd_ok=abs(x.sd_pop - x.sd_p) <= tol or abs(x.sd_sample - x.sd_p) <= tol,
                         min_ok=abs(x["min"] - x.min_p) <= tol, max_ok=abs(x["max"] - x.max_p) <= tol,
                         recomputed=f"{x['mean']:.4g} ({x.sd_pop:.4g}) [{x['min']:.4g}, {x['max']:.4g}]",
                         printed=f"{x.mean_p:g} ({x.sd_p:g}) [{x.min_p:g}, {x.max_p:g}]"))
    return pd.DataFrame(rows)


def fig1(recs, out):
    rows = [dict(split=s, recording=f, mean_u=d["u"].mean(), mean_n=d["n"].mean(), sd_deltal=d["deltal"].std(ddof=0))
            for s, dd in recs.items() for f, d in dd.items()]
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, col in zip(axes, ("mean_u", "mean_n", "sd_deltal")):
        for k, s in enumerate(("train", "test", "ood")):
            v = df[df.split == s][col]
            ax.plot(v, np.full(len(v), -k) + np.random.default_rng(0).uniform(-0.15, 0.15, len(v)), "o", ms=4)
        ax.set_yticks([0, -1, -2], ["Training", "ID test", "OOD test"])
        ax.set_title(col)
    axes[0].axvline(15 * 0.5144, ls="--", color="r")
    fig.tight_layout()
    fig.savefig(f"{out}/fig1_recomputed.pdf")
    plt.close(fig)
    return df


def fig5(out):
    o1 = pd.read_csv("experiments/analysis/v3/posthoc/o1_coverage_breakdown.csv")
    a = o1[o1.split == "test"][["construction", "level", "coverage_mean"]].assign(
        excess_pp=lambda x: 100 * (x.coverage_mean - x.level))
    S = pd.read_csv("experiments/analysis/v3/bootstrap/summary_test.csv").assign(split="test")
    So = pd.read_csv("experiments/analysis/v3/bootstrap/summary_ood_test.csv").assign(split="ood_test")
    m = {"conformal_lstm": "AR-SCP LSTM", "conformal_mlp": "AR-SCP MLP", "ensemble_lstm": "EN-SCP LSTM",
         "ensemble_mlp": "EN-SCP MLP", "mcd_lstm": "DN-SCP LSTM", "mcd_mlp": "DN-SCP MLP",
         "gaussian_lstm": "GN-SCP LSTM", "gaussian_mlp": "GN-SCP MLP"}
    b = pd.concat([S, So])
    b = b[b.method.isin(m) & b.statistic.str.startswith("coverage_")].assign(
        construction=lambda x: x.method.map(m), channel=lambda x: x.statistic.str.replace("coverage_", ""),
        coverage_pct=lambda x: 100 * x.estimate)[["split", "construction", "channel", "coverage_pct"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    for c, g in a.groupby("construction"):
        ax1.plot(100 * g.level, g.excess_pp, "o-", label=c)
    ax1.legend(fontsize=6)
    ax1.set_xlabel("nominal (%)")
    ax1.set_ylabel("empirical - nominal (pp)")
    chans = ["u", "v", "p", "r", "phi"]
    for c, g in b.groupby("construction"):
        for sp, off in (("test", 0), ("ood_test", 0.4)):
            gg = g[g.split == sp].set_index("channel").reindex(chans)
            ax2.plot(np.arange(5) + off, gg.coverage_pct, "o", ms=4)
    ax2.axhline(90, ls="--")
    ax2.set_xticks(np.arange(5) + 0.2, chans)
    fig.tight_layout()
    fig.savefig(f"{out}/fig5_recomputed.pdf")
    plt.close(fig)
    return pd.concat([a.assign(panel="a"), b.assign(panel="b")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/analysis/v3/supervisor_checks")
    ap.add_argument("--tex", help="manuscript source; if given, the printed table is checked against the recomputed values")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    recs = {s: load(s) for s in SETS}
    t1 = table1(recs)
    t1.to_csv(f"{args.out}/table1_recomputed.csv", index=False)
    if args.tex:
        chk = check_table1(t1, parse_table1(args.tex))
        chk.to_csv(f"{args.out}/table1_check.csv", index=False)
        bad = chk[~(chk.mean_ok & chk.sd_ok & chk.min_ok & chk.max_ok)]
        print(f"Data-range table: {len(chk) - len(bad)}/{len(chk)} cells match within rounding")
        if len(bad):
            print(bad.to_string())
    f1 = fig1(recs, args.out)
    f1.to_csv(f"{args.out}/fig1_per_recording.csv", index=False)
    fig5(args.out).to_csv(f"{args.out}/fig5_values.csv", index=False)
    print("Froude numbers: service %.3f, max train %.3f, max OOD %.3f" % tuple(
        u / np.sqrt(G * LPP) for u in (15 * 0.5144, t1.query("split=='train' and channel=='u'")["max"].iloc[0],
                                       t1.query("split=='ood' and channel=='u'")["max"].iloc[0])))
    print(f"wrote checks to {args.out}")


if __name__ == "__main__":
    main()
