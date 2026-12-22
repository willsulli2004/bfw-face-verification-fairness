"""
Figures, drawn from the DET-curve CSVs written by det_curves.py.

  figures/figure1_det.png              Figure 1: pooled test-set DET curve of
                                       each architecture in one panel
  figures/det_curves_by_subgroup.png   DET curves per subgroup, one panel per
                                       architecture, with each subgroup's
                                       operating point at the global 1% FAR threshold

Both axes use a normal-deviate scale. Needs matplotlib.

    python src/figures.py [--results DIR] [--out DIR]
"""
import argparse
import csv
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ARCHS, OUT, REPO  # noqa: E402

TITLES = dict(sphereface="SphereFace", vgg16="VGG16", resnet50="ResNet50", senet50="SENet50")


class _N:
    @staticmethod
    def ppf(x):
        f = NormalDist().inv_cdf
        return np.array([f(v) for v in np.atleast_1d(x)]) if np.ndim(x) else f(x)


norm = _N()


def figure1(pooled_csv, out):
    """Figure 1: pooled DET curves of the four architectures in one panel."""
    d = pd.read_csv(pooled_csv)
    COL = {'sphereface': '#257de0', 'vgg16': '#f47230', 'resnet50': '#00b894', 'senet50': '#f2a600'}
    LS = {'sphereface': '-', 'vgg16': '--', 'resnet50': '-.', 'senet50': ':'}
    with plt.rc_context({'font.family': 'serif', 'font.size': 9}):
        fig, ax = plt.subplots(figsize=(3.5, 3.2), dpi=300)
        lo, hi = 1e-4, 0.5
        for a in ['sphereface', 'vgg16', 'resnet50', 'senet50']:
            g = d[d.arch == a]; g = g[(g.FMR > 0) & (g.FNMR > 0) & (g.FMR < 1) & (g.FNMR < 1)]
            ax.plot(norm.ppf(g.FMR), norm.ppf(g.FNMR), LS[a], color=COL[a], lw=1.5, label=TITLES[a])
        ax.axvline(norm.ppf(0.01), color='#888888', lw=0.8, ls=(0, (2, 2)))
        ax.text(norm.ppf(0.01) + 0.05, norm.ppf(0.0012), '1% FMR', fontsize=7, color='#555555')
        ticks = [1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5]; lab = ['0.01', '0.1', '1', '5', '20', '50']
        ax.set_xticks(norm.ppf(ticks)); ax.set_xticklabels(lab)
        yt = [1e-3, 1e-2, 0.05, 0.2, 0.5, 0.8, 0.95]; ax.set_yticks(norm.ppf(yt))
        ax.set_yticklabels(['0.1', '1', '5', '20', '50', '80', '95'])
        ax.set_xlim(norm.ppf(lo), norm.ppf(hi)); ax.set_ylim(norm.ppf(1e-3), norm.ppf(0.97))
        ax.set_xlabel('False match rate, FMR (%)'); ax.set_ylabel('False non-match rate, FNMR (%)')
        ax.grid(color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, loc='lower left')
        fig.tight_layout(); fig.savefig(out, dpi=300)
        plt.close(fig)


def det_grid(pooled_csv, by_subgroup_csv, out):
    """Per-subgroup DET curves, one panel per architecture."""
    z = np.vectorize(lambda p: NormalDist().inv_cdf(min(max(p, 5e-5), 1 - 5e-5)))
    pooled, by_sg = list(csv.DictReader(open(pooled_csv))), list(csv.DictReader(open(by_subgroup_csv)))
    colour = dict(asian="#0072B2", black="#D55E00", indian="#009E73", white="#CC79A7")   # Okabe-Ito
    ticks = [1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 0.8, 0.95]
    labels = ["0.01", "0.1", "1", "5", "20", "50", "80", "95"]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'text.hinting': 'force_autohint'}):   # matplotlib defaults
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), sharex=True, sharey=True)
        for ax, arch in zip(axes.ravel(), ARCHS):
            for sgn in sorted({r["subgroup"] for r in by_sg}):
                r = [x for x in by_sg if x["arch"] == arch and x["subgroup"] == sgn]
                eth, sex = sgn.split("_")
                ax.plot(z([float(x["FMR"]) for x in r]), z([float(x["FNMR"]) for x in r]), color=colour[eth], lw=1.1,
                        ls="-" if sex == "males" else "--", label=f"{eth.capitalize()} {sex}")
                ax.plot(z(float(r[0]["FMR_at_global_1pct"])), z(float(r[0]["FNMR_at_global_1pct"])), "o",
                        color=colour[eth], ms=3.5, mfc="white" if sex == "females" else colour[eth])
            r = [x for x in pooled if x["arch"] == arch]
            ax.plot(z([float(x["FMR"]) for x in r]), z([float(x["FNMR"]) for x in r]), color="black", lw=1.6,
                    label="All subgroups pooled")
            ax.set_title(TITLES[arch], fontsize=10)
            ax.set_xticks(z(ticks)); ax.set_xticklabels(labels, fontsize=8)
            ax.set_yticks(z(ticks)); ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlim(z(1e-4), z(0.6)); ax.set_ylim(z(2e-3), z(0.98))
            ax.grid(True, lw=0.3, color="0.85")
        for ax in axes[1]:
            ax.set_xlabel("False match rate (%)", fontsize=9)
        for ax in axes[:, 0]:
            ax.set_ylabel("False non-match rate (%)", fontsize=9)
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
        fig.text(0.5, 0.075, "Markers: each subgroup's operating point at the global 1% FAR threshold",
                 ha="center", fontsize=7.5)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        fig.savefig(out, dpi=300)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw the DET figures from the result CSVs.")
    p.add_argument("--results", type=Path, default=OUT, help="folder with det_curves_*.csv (default: results/)")
    p.add_argument("--out", type=Path, default=REPO / "figures", help="output folder (default: figures/)")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    pooled, by_sg = a.results / "det_curves_pooled.csv", a.results / "det_curves_by_subgroup.csv"
    figure1(pooled, a.out / "figure1_det.png")
    print(f"Figure 1 -> {a.out / 'figure1_det.png'}")
    det_grid(pooled, by_sg, a.out / "det_curves_by_subgroup.png")
    print(f"per-subgroup DET grid -> {a.out / 'det_curves_by_subgroup.png'}")


if __name__ == "__main__":
    main()
