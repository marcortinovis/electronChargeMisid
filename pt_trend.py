#!/usr/bin/env python3
"""
Qualitative look at the pT dependence of the charge mis-ID rate inside each |eta| bin,
from the <tag>_events.npz files written by rate_from_data.py (use --dump-only to make them without fitting).

Only events with BOTH electrons in the same |eta| bin k are used. There the same-sign fraction is
f = eps_a + eps_b ~ 2*eps_k, so  eps_hat = f/2  is read off directly, no fit needed. It is plotted against
the pT of the softer and of the harder electron. The grey line (right axis, spanning the full |eta| bin)
is the mean |eta| of the events in each pT bin: if it drifts, a pT trend can be an |eta| effect in disguise.

NO background subtraction: SS events also contain non-charge-flip background. Try a few --window values:
a trend that survives them is not a background artefact.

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
            sys.exit(f"{p} has no pT: it was written by an older version of rate_from_data.py.\n"
                     f"Regenerate it with:  python3 rate_from_data.py --dump-only ...")
        e = d["eta_edges"]
        if edges is None:
            edges = e
        elif not np.array_equal(edges, e):
            sys.exit(f"{p}: eta_edges {e} differ from {edges}; do not mix files with different binnings")
        for k in keys:
            out[k].append(d[k])
    return {k: np.concatenate(v) for k, v in out.items()}, np.asarray(edges, float)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+", help="*_events.npz files (same |eta| edges); they are added together")
    ap.add_argument("--pt-edges", type=float, nargs="+", default=[20, 30, 40, 50, 60, 100])
    ap.add_argument("--window", type=float, default=10.0, help="keep |mll - 91.2| < WINDOW GeV (default 10)")
    ap.add_argument("--min-total", type=int, default=50, help="skip pT bins with fewer events (default 50)")
    ap.add_argument("--out", default="pt_trend.png")
    a = ap.parse_args()

    d, eta_edges = load(a.npz)
    pt_edges = np.asarray(a.pt_edges, float)
    sel = np.abs(d["mll"] - 91.2) < a.window
    ss, e0, e1, p0, p1 = (d[k][sel] for k in ("ss", "abs_eta0", "abs_eta1", "ele_pt0", "ele_pt1"))
    ix0 = np.digitize(e0, eta_edges) - 1
    ix1 = np.digitize(e1, eta_edges) - 1
    pt_soft, pt_hard = np.minimum(p0, p1), np.maximum(p0, p1)
    nb = len(eta_edges) - 1
    print(f"{len(d['mll'])} events in the files, {sel.sum()} inside |mll-91.2| < {a.window} GeV")

    fig, axes = plt.subplots(nb, 2, figsize=(11, 3.2 * nb), squeeze=False, sharex=True)
    rows = []
    for k in range(nb):
        diag = (ix0 == k) & (ix1 == k)
        print(f"\n|eta| in [{eta_edges[k]:g}, {eta_edges[k+1]:g}):  {diag.sum()} events with both electrons in this bin "
              f"({ss[diag].sum()} same-sign)")
        for c, (name, pt) in enumerate((("softer", pt_soft), ("harder", pt_hard))):
            ax = axes[k, c]
            ib = np.digitize(pt, pt_edges) - 1
            x, xe, y, ylo, yhi, em = [], [], [], [], [], []
            print(f"  vs pT of the {name} electron:   pT bin       n    n_SS    eps_hat      <|eta|>")
            for j in range(len(pt_edges) - 1):
                m = diag & (ib == j)
                n, kss = int(m.sum()), int(ss[m].sum())
                if n < a.min_total:
                    continue
                lo, hi = wilson(kss, n)
                eps = kss / n / 2
                meta = np.mean(np.concatenate([e0[m], e1[m]]))             # mean |eta| of the electrons in this bin
                x.append(0.5 * (pt_edges[j] + pt_edges[j + 1])); xe.append(0.5 * (pt_edges[j + 1] - pt_edges[j]))
                y.append(eps); ylo.append(eps - lo / 2); yhi.append(hi / 2 - eps); em.append(meta)
                rows.append([f"{eta_edges[k]:g}-{eta_edges[k+1]:g}", name, pt_edges[j], pt_edges[j + 1], n, kss,
                             eps, lo / 2, hi / 2, meta])
                print(f"                              {pt_edges[j]:5g}-{pt_edges[j+1]:<5g} {n:7d} {kss:6d}   {eps:.2e}     {meta:.3f}")
            ax.set_title(f"|η| in [{eta_edges[k]:g}, {eta_edges[k+1]:g})  –  vs pT of the {name} electron", fontsize=10)
            if x:
                ax.errorbar(x, y, yerr=[ylo, yhi], xerr=xe, fmt="o", color="indianred", capsize=3)
                # scale the y axis to the well-measured bins; a very uncertain point may run off the top
                good = [yy + hh for yy, ll, hh in zip(y, ylo, yhi) if 0.5 * (ll + hh) < 0.5 * max(yy, 1e-12)]
                ax.set_ylim(0, 1.25 * max(good) if good else None)
                ax2 = ax.twinx()
                ax2.plot(x, em, ":", marker=".", color="grey")
                ax2.set_ylim(eta_edges[k], eta_edges[k + 1])
                ax2.tick_params(axis="y", colors="grey", labelsize=8)
            else:
                ax.text(0.5, 0.5, f"no pT bin with ≥ {a.min_total} events", ha="center", va="center", transform=ax.transAxes)
            ax.set_ylabel("ε̂ = f_SS / 2")
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("pT [GeV]")
    fig.suptitle(f"same-sign fraction / 2 (both electrons in the same |η| bin), |mll − 91.2| < {a.window:g} GeV; "
                 f"grey = mean |η| (right axis, full bin)", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    csv_path = os.path.splitext(a.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["eta_bin", "pt_of", "pt_lo", "pt_hi", "n", "n_ss", "eps_hat", "eps_lo", "eps_hi", "mean_abs_eta"])
        w.writerows(rows)
    print(f"\nwrote {a.out} and {csv_path}")

if __name__ == "__main__":
    main()