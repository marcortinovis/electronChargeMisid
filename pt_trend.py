#!/usr/bin/env python3
"""
pT dependence of the same-sign fraction in every 2D (|eta|, |eta|) bin of the Z->ee pair,
from the <tag>_events.npz files written by rate_from_fit.py (use --dump-only to make them without fitting).

The figure is an nb x nb grid. Panel (row i, column j) holds the events with one electron in |eta| bin i
and the other in |eta| bin j, and shows f_SS = n_SS / n against the pT of the electron in bin i (the row's bin).
So panels (i, j) and (j, i) show the same events, binned in the pT of one electron or the other.
On the diagonal both electrons are in the same bin, so f_SS is shown against the pT of the softer and of the
harder electron. In cell (i, j), f_SS ~ eps_i + eps_j.

NO background subtraction: try a few --window values; a trend that survives them is not a background artefact.

usage:  python3 pt_trend.py data_fit_results/2024_*_events.npz --window 10
"""
import argparse, csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def wilson(k, n, z=1.0):
    """Wilson score interval for k successes in n trials (z=1: ~68%). Still sensible for k = 0."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(centre - half, 0.0), centre + half

def load(paths):
    keys = ("mll", "ss", "abs_eta0", "abs_eta1", "ele_pt0", "ele_pt1")
    out, edges = {k: [] for k in keys}, None
    for p in paths:
        d = np.load(p)
        if "ele_pt0" not in d.files:
            sys.exit(f"{p} has no pT: it was written by an older version of rate_from_fit.py.\n"
                     f"Regenerate it with:  python3 rate_from_fit.py --dump-only ...")
        e = d["eta_edges"]
        if edges is None:
            edges = e
        elif not np.array_equal(edges, e):
            sys.exit(f"{p}: eta_edges {e} differ from {edges}; do not mix files with different binnings")
        for k in keys:
            out[k].append(d[k])
    return {k: np.concatenate(v) for k, v in out.items()}, np.asarray(edges, float)

def profile(mask, pt, ss, pt_edges, min_total):
    """f_SS in each pT bin for the selected events: list of (pt_lo, pt_hi, n, n_ss, f, f_lo, f_hi)."""
    ib = np.digitize(pt, pt_edges) - 1
    out = []
    for b in range(len(pt_edges) - 1):
        m = mask & (ib == b)
        n, kss = int(m.sum()), int(ss[m].sum())
        if n < min_total:
            continue
        lo, hi = wilson(kss, n)
        out.append((pt_edges[b], pt_edges[b + 1], n, kss, kss / n, lo, hi))
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+", help="*_events.npz files (same |eta| edges); they are added together")
    ap.add_argument("--pt-edges", type=float, nargs="+", default=[20, 30, 40, 50, 60, 100])
    ap.add_argument("--window", type=float, default=10.0, help="keep |mll - 91.2| < WINDOW GeV (default 10)")
    ap.add_argument("--min-total", type=int, default=50, help="skip pT bins with fewer events (default 50)")
    ap.add_argument("--outdir", default="pt_trend_from_fit")
    ap.add_argument("--tag", required=True, help="tag for results, used in the filename of the csv and the png summaries")
    a = ap.parse_args()

    d, eta_edges = load(a.npz)
    pt_edges = np.asarray(a.pt_edges, float)
    sel = np.abs(d["mll"] - 91.2) < a.window
    ss, e0, e1, p0, p1 = (d[k][sel] for k in ("ss", "abs_eta0", "abs_eta1", "ele_pt0", "ele_pt1"))
    ss = ss.astype(bool)
    ix0 = np.digitize(e0, eta_edges) - 1
    ix1 = np.digitize(e1, eta_edges) - 1
    nb = len(eta_edges) - 1
    lab = [f"[{eta_edges[k]:g}, {eta_edges[k+1]:g})" for k in range(nb)]
    print(f"{len(d['mll'])} events in the files, {sel.sum()} inside |mll-91.2| < {a.window} GeV")

    fig, axes = plt.subplots(nb, nb, figsize=(3.3 * nb, 2.7 * nb), squeeze=False, sharex=True)
    rows = []
    for i in range(nb):
        for j in range(nb):
            ax = axes[i, j]
            in_a = (ix0 == i) & (ix1 == j)          # electron 0 in bin i, electron 1 in bin j
            in_b = (ix0 == j) & (ix1 == i)          # the other way round
            cell = in_a | in_b
            if i == j:
                series = [("softer", np.minimum(p0, p1), "tab:blue"), ("harder", np.maximum(p0, p1), "tab:red")]
            else:
                series = [(f"e in {lab[i]}", np.where(in_a, p0, p1), "black")]
            print(f"\n|eta| {lab[i]} x {lab[j]}:  {cell.sum()} events ({ss[cell].sum()} same-sign)")

            tops = []
            for s, (name, pt, col) in enumerate(series):
                prof = profile(cell, pt, ss, pt_edges, a.min_total)
                if not prof:
                    continue
                print(f"  vs pT of {name}:   pT bin       n    n_SS    f_SS")
                shift = (s - 0.5 * (len(series) - 1)) * 1.5          # separate the two diagonal series a little
                x = [0.5 * (r[0] + r[1]) + shift for r in prof]
                xe = [0.5 * (r[1] - r[0]) for r in prof]
                y = [r[4] for r in prof]
                yerr = [[r[4] - r[5] for r in prof], [r[6] - r[4] for r in prof]]
                ax.errorbar(x, y, yerr=yerr, xerr=xe, fmt="o", ms=3, color=col, capsize=2,
                            label=name if i == j else None)
                for lo, hi, n, kss, f, flo, fhi in prof:
                    print(f"                    {lo:5g}-{hi:<5g} {n:7d} {kss:6d}   {f:.2e}")
                    rows.append([lab[i], lab[j], name, lo, hi, n, kss, f, flo, fhi])
                    if fhi - flo < f:                                 # well-measured points set the y range
                        tops.append(fhi)
            if tops:
                ax.set_ylim(0, 1.25 * max(tops))
            elif not ax.has_data():
                ax.text(0.5, 0.5, f"no pT bin with\n≥ {a.min_total} events", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="grey")
            if i == j and ax.has_data():
                ax.legend(fontsize=7, loc="upper left")
            ax.text(0.98, 0.97, f"n = {cell.sum()},  n_SS = {ss[cell].sum()}", ha="right", va="top",
                    transform=ax.transAxes, fontsize=7, color="dimgrey")
            ax.tick_params(labelsize=7)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(f"|η| {lab[i]}\nf_SS", fontsize=9)
            if i == nb - 1:
                ax.set_xlabel(f"pT [GeV]   (other e: |η| {lab[j]})", fontsize=8)

    fig.suptitle(f"same-sign fraction vs pT of the electron in the row's |η| bin "
                 f"(diagonal: softer / harder), |mll − 91.2| < {a.window:g} GeV", fontsize=10)
    fig.tight_layout()
    figname = os.path.join(a.outdir, f"{a.tag}_pt_trend.png")
    fig.savefig(figname, dpi=130, bbox_inches="tight")
    csv_path = os.path.join(a.outdir, f"{a.tag}_pt_trend.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eta_row", "eta_col", "pt_of", "pt_lo", "pt_hi", "n", "n_ss", "f_ss", "f_lo", "f_hi"])
        w.writerows(rows)
    print(f"\nwrote {figname} and {csv_path}")

if __name__ == "__main__":
    main()