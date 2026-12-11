"""Plot the fitted eps from the CSV written by `rate_from_fit.py --merge` (summary_eps.csv).

One plot per (signal model, fit variant, binning): eps in each |eta| bin, one marker series per
run (data) or per year (MC), with MINOS errors where they exist. Only the saved CSV is read,
nothing is refitted.

    python plot_fit.py <outdir>/summary_eps.csv
"""
import csv
import os
import re
import sys

import numpy as np
import ROOT

from mc_plotting import YEAR_COLORS, YEAR_MARKERS
from variables import VARIABLES

ROOT.gROOT.SetBatch(True)   # canvases are saved, never displayed


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):                 # blank cell, e.g. MINOS skipped
        return np.nan


def read_fits(csv_path):
    """One dict per fit tag found in the csv (merged summary or a single <tag>_eps.csv)."""
    by_tag = {}
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            by_tag.setdefault(r["tag"], []).append(r)

    fits = []
    for tag, rows in by_tag.items():
        rows.sort(key=lambda r: float(r["eta_lo"]))
        eps = np.array([_num(r["value"]) for r in rows])
        err = np.nan_to_num(np.array([_num(r["err_sym"]) for r in rows]))
        hi = np.array([_num(r["minos_hi"]) for r in rows])
        lo = np.array([_num(r["minos_lo"]) for r in rows])          # ROOT stores the lower MINOS error as negative
        r0 = rows[0]
        if not (r0["migrad"] == "0" and r0["hesse"] == "0" and r0["covQual"] == "3"):
            print(f"warning: {tag}: fit not fully converged "
                  f"(migrad {r0['migrad']}, hesse {r0['hesse']}, covQual {r0['covQual']}); plotted anyway")
        fits.append(dict(
            tag=tag, signal=r0["signal"], year=r0["year"],
            variant=re.search(r"((?:_2stage)?(?:_tc\d)?)$", tag).group(1),   # "", "_2stage", "_tc2", "_2stage_tc2"
            label=r0["run"] or r0["year"],                                    # data: run, MC: year (run is blank)
            edges=[float(r["eta_lo"]) for r in rows] + [float(rows[-1]["eta_hi"])],
            eps=eps,
            eyh=np.where(np.isfinite(hi), hi, err),                           # fall back to the symmetric error
            eyl=np.where(np.isfinite(lo), np.abs(lo), err)))
    return fits


def plot_fit_summary(csv_path, formats=("png", "pdf")):
    """Write summary_eps_<signal>[_2stage][_tcN].{png,pdf} next to the csv."""
    outdir = os.path.dirname(os.path.abspath(csv_path))
    groups = {}
    for f in read_fits(csv_path):
        groups.setdefault((f["signal"], f["variant"], tuple(f["edges"])), []).append(f)
    used = {}
    for (signal, variant, edges), entries in groups.items():
        base = f"summary_eps_{signal}{variant}"
        used[base] = used.get(base, 0) + 1
        name = base if used[base] == 1 else f"{base}_binning{used[base]}"   # same signal/variant, other edges
        entries.sort(key=lambda f: f["label"])
        _plot_group(name, outdir, signal, variant, list(edges), entries, formats)


ETA_COLORS = [ROOT.kBlack, ROOT.kAzure + 1, ROOT.kRed + 1, ROOT.kGreen + 2, ROOT.kOrange + 7]


def _plot_group(name, outdir, signal, variant, edges, entries, formats):
    """x = run (data) / year (MC), one colour per |eta| bin, single marker style."""
    ROOT.gStyle.SetOptStat(0)
    entries = sorted(entries, key=lambda f: (f["year"], f["label"]))
    nb, nx = len(edges) - 1, len(entries)
    a = lambda v: np.ascontiguousarray(v, dtype=np.float64)

    eps = np.array([f["eps"] for f in entries])           # shape (nx, nb)
    eyl = np.array([f["eyl"] for f in entries])
    eyh = np.array([f["eyh"] for f in entries])
    good = eps[np.isfinite(eps) & (eps > 0)]              # log scale: eps = 0 cannot be shown
    if good.size == 0:
        print(f"{name}: no positive eps values, nothing to plot")
        return

    W, H = max(800, 50 * nx + 250), 600
    lm, rm = 110 / W, 30 / W
    maxlen = max(len(f["label"]) for f in entries)
    bm = min(0.40, (35 + 6 * maxlen) / H)

    keep = []                                              # ROOT objects must outlive SaveAs
    c = ROOT.TCanvas(f"c_{name}", "", W, H)
    c.SetLeftMargin(lm); c.SetRightMargin(rm); c.SetBottomMargin(bm); c.SetLogy()

    frame = ROOT.TH1D(f"frame_{name}",
                      f";{'year' if all(f['label'] == f['year'] for f in entries) else 'run'};"
                      "#varepsilon (charge-flip probability)", nx, 0, nx)
    frame.SetDirectory(0)
    for i, f in enumerate(entries):
        frame.GetXaxis().SetBinLabel(i + 1, f["label"])
    frame.GetXaxis().LabelsOption("v")                     # vertical labels
    frame.GetXaxis().SetLabelSize(0.035)
    frame.GetYaxis().SetTitleOffset(110 / 80 * 0.8)
    frame.SetMinimum(good.min() / 3)
    frame.SetMaximum(good.max() * 10)                      # room for the legend
    frame.Draw("AXIS")
    keep.append(frame)

    # year separators + year text (data only: for MC the label already is the year)
    years = [f["year"] for f in entries]
    if not all(f["label"] == f["year"] for f in entries):
        txt = ROOT.TLatex(); txt.SetNDC(); txt.SetTextSize(0.03); txt.SetTextAlign(21)
        keep.append(txt)
        start = 0
        for i in range(1, nx + 1):
            if i == nx or years[i] != years[start]:
                if i < nx:
                    ln = ROOT.TLine(i, frame.GetMinimum(), i, frame.GetMaximum())
                    ln.SetLineStyle(2); ln.SetLineColor(ROOT.kGray + 1)
                    ln.Draw(); keep.append(ln)
                xmid = lm + (start + i) / 2 / nx * (1 - lm - rm)
                txt.DrawLatex(xmid, bm + 0.02, years[start])
                start = i

    leg = ROOT.TLegend(lm + 0.02, 0.77, 1 - rm - 0.02, 0.88)
    leg.SetBorderSize(0); leg.SetFillStyle(0); leg.SetNColumns(min(nb, 4))

    for j in range(nb):
        ok = np.isfinite(eps[:, j]) & (eps[:, j] > 0)
        if not ok.any():
            continue
        x = np.arange(nx) + 0.5 + (j - (nb - 1) / 2) * 0.5 / nb      # small offset within a column
        zero = np.zeros(ok.sum())
        g = ROOT.TGraphAsymmErrors(int(ok.sum()), a(x[ok]), a(eps[ok, j]), a(zero), a(zero),
                                   a(eyl[ok, j]), a(eyh[ok, j]))
        col = ETA_COLORS[j % len(ETA_COLORS)]
        g.SetMarkerStyle(20); g.SetMarkerSize(0.9)
        g.SetMarkerColor(col); g.SetLineColor(col)
        g.Draw("P SAME")
        leg.AddEntry(g, f"{edges[j]:g} < |#eta| < {edges[j+1]:g}", "lep")
        keep.append(g)
    leg.Draw()

    label = f"Z#rightarrowee, {signal} fit" + (", two-stage" if "_2stage" in variant else "")
    tc = re.search(r"_tc(\d)", variant)
    label += f", tightCharge #geq {tc.group(1)}" if tc else ", no tightCharge cut"
    t2 = ROOT.TLatex(); t2.SetNDC(); t2.SetTextSize(0.035)
    t2.DrawLatex(lm + 0.02, 0.92, label)
    keep.append(t2)

    for ext in formats:
        c.SaveAs(os.path.join(outdir, f"{name}.{ext}"))
    c.Close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    plot_fit_summary(sys.argv[1])