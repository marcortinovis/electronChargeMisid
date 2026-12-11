"""Plots and plot-data I/O for the MC charge-flip study.

Per-year step : save_plot_data(...) + plot_results(...)
Merge step    : plot_merged(outdir)   (reads the <tag>_plotdata.json written above)

This module does not import the analysis script; it only needs objects with the
attributes used below (BinResult-like `bins`, EpsResult-like `eps`).
"""
import glob
import json
import os

import numpy as np
import ROOT

from variables import VARIABLES

ROOT.gROOT.SetBatch(True)   # canvases are saved, never displayed


# ----------------------------------------------------------------- helpers
def _th1(name, edges, values, errors):
    """TH1D with variable binning; nan bins are left empty."""
    xe = np.asarray(edges, dtype=np.float64)
    h = ROOT.TH1D(name, "", len(xe) - 1, xe)
    h.SetDirectory(0)
    for k, (v, e) in enumerate(zip(values, errors), start=1):
        if np.isfinite(v):
            h.SetBinContent(k, v)
            h.SetBinError(k, e if np.isfinite(e) else 0.)
    return h


def _selection_label(year, tight_charge):
    tc = f"tightCharge #geq {tight_charge}" if tight_charge else "no tightCharge cut"
    mc = f"MC {year}" if year else "MC"
    return f"{mc}, Z#rightarrowee, {tc}"


def _make_ratio_canvas(name):
    """800x800 canvas with a big top pad and a small bottom (ratio) pad."""
    c = ROOT.TCanvas(f"c_{name}", "", 800, 800)
    top = ROOT.TPad(f"top_{name}", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad(f"bot_{name}", "", 0, 0, 1, 0.3)
    for p in (top, bot):
        ROOT.SetOwnership(p, False)                 # the canvas deletes its pads
        p.SetLeftMargin(0.14); p.SetRightMargin(0.05)
    top.SetBottomMargin(0.02)
    bot.SetTopMargin(0.03); bot.SetBottomMargin(0.33)
    top.Draw(); bot.Draw()
    return c, top, bot


def _style_ratio_axes(h, axis_title):
    """Axis cosmetics shared by the ratio pads of the per-year and merged plots."""
    h.GetYaxis().SetTitle("#varepsilon / truth")
    h.GetYaxis().SetNdivisions(505)
    h.GetXaxis().SetTitle(axis_title)
    for ax in (h.GetXaxis(), h.GetYaxis()):
        ax.SetLabelSize(0.11); ax.SetTitleSize(0.12)
    h.GetYaxis().SetTitleOffset(0.55); h.GetXaxis().SetTitleOffset(1.1)


def truth_rate(bins):
    """Per-electron MC-truth flip rate and its binomial error, per bin."""
    rate = np.array([b.rate for b in bins], dtype=float)
    n_el = np.array([b.n_total for b in bins], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_err = np.sqrt(rate * (1 - rate) / n_el)
    return rate, rate_err


# --------------------------------------------------------------- plot data
def save_plot_data(tag, outdir, bins, eps, edges, var, year, tight_charge):
    """Write <tag>_plotdata.json: the numbers the plots need, so --merge can redraw all years together."""
    os.makedirs(outdir, exist_ok=True)
    rate, rate_err = truth_rate(bins)
    data = dict(tag=tag, year=str(year), var=var, tight_charge=int(tight_charge),
                edges=[float(e) for e in edges],
                truth=rate.tolist(), truth_err=rate_err.tolist(),
                eps=np.asarray(eps.eps, float).tolist(), eps_err=np.asarray(eps.err, float).tolist())
    with open(os.path.join(outdir, f"{tag}_plotdata.json"), "w") as f:
        json.dump(data, f, indent=1)          # nan is written as NaN and read back as nan


def load_plot_data(outdir):
    """Group the per-year *_plotdata.json files by (variable, tight charge, edges):
    only results with the same binning can share an axis."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(outdir, "mc_*_plotdata.json"))):
        with open(path) as f:
            d = json.load(f)
        groups.setdefault((d["var"], d["tight_charge"], tuple(d["edges"])), []).append(d)
    return groups


# ------------------------------------------------------------ per-year plots
def plot_results(tag, outdir, bins, eps, edges, var="eta", year="", tight_charge=0,
                 formats=("png", "pdf")):
    """Save two plots in outdir:
      <tag>_flip_rate : truth-level per-electron flip rate vs eps from SS pairs, with ratio pad
      <tag>_ss_matrix : SS fraction P_ij per (bin of e0, bin of e1)"""
    os.makedirs(outdir, exist_ok=True)
    ROOT.gStyle.SetOptStat(0)
    _plot_flip_rate(tag, outdir, bins, eps, edges, var, year, tight_charge, formats)
    _plot_ss_matrix(tag, outdir, eps, edges, var, year, tight_charge, formats)


def _plot_flip_rate(tag, outdir, bins, eps, edges, var, year, tight_charge, formats):
    axis = VARIABLES[var]["axis"]
    nb = len(edges) - 1
    xe = np.asarray(edges, dtype=np.float64)

    # ---- truth rate (binomial error) and eps (toy error)
    rate, rate_err = truth_rate(bins)
    h_truth = _th1(f"h_truth_{tag}", edges, rate, rate_err)
    h_eps = _th1(f"h_eps_{tag}", edges, eps.eps, eps.err)

    h_truth.SetMarkerStyle(20); h_truth.SetMarkerColor(ROOT.kBlack); h_truth.SetLineColor(ROOT.kBlack)
    h_eps.SetMarkerStyle(25);   h_eps.SetMarkerColor(ROOT.kRed + 1); h_eps.SetLineColor(ROOT.kRed + 1)
    h_eps.SetLineWidth(2)

    c, top, bot = _make_ratio_canvas(f"rate_{tag}")

    # top pad: both estimates
    top.cd()
    vals = [h.GetBinContent(k) for h in (h_truth, h_eps) for k in range(1, nb + 1)]
    pos = [v for v in vals if v > 0]
    if pos:
        top.SetLogy()
        h_truth.SetMinimum(min(pos) / 3)
        h_truth.SetMaximum(max(pos) * 10)
    h_truth.GetYaxis().SetTitle("charge-flip probability")
    h_truth.GetYaxis().SetTitleSize(0.05); h_truth.GetYaxis().SetTitleOffset(1.3)
    h_truth.GetXaxis().SetLabelSize(0)
    h_truth.Draw("E1")
    h_eps.Draw("E1 SAME")

    leg = ROOT.TLegend(0.50, 0.74, 0.92, 0.88)
    leg.SetBorderSize(0); leg.SetFillStyle(0)
    leg.AddEntry(h_truth, "MC truth (per electron)", "lep")
    leg.AddEntry(h_eps, "#varepsilon from SS-pair fit", "lep")
    leg.Draw()

    txt = ROOT.TLatex()
    txt.SetNDC(); txt.SetTextSize(0.035)
    txt.DrawLatex(0.16, 0.92, _selection_label(year, tight_charge))

    # bottom pad: eps / truth
    # (errors combined as uncorrelated; both come from the same events, so this is conservative)
    bot.cd()
    ratio = h_eps.Clone(f"h_ratio_{tag}")
    ratio.SetDirectory(0)
    ratio.Divide(h_truth)
    r = [ratio.GetBinContent(k) for k in range(1, nb + 1) if h_truth.GetBinContent(k) > 0
         and h_eps.GetBinContent(k) > 0]
    lo = min([0.8] + [v - 0.1 for v in r]); hi = max([1.2] + [v + 0.1 for v in r])
    ratio.SetMinimum(max(lo, 0.)); ratio.SetMaximum(hi)
    _style_ratio_axes(ratio, axis)
    ratio.Draw("E1")
    one = ROOT.TLine(xe[0], 1., xe[-1], 1.)
    one.SetLineStyle(2)
    one.Draw()

    for ext in formats:
        c.SaveAs(os.path.join(outdir, f"{tag}_flip_rate.{ext}"))
    c.Close()


def _plot_ss_matrix(tag, outdir, eps, edges, var, year, tight_charge, formats):
    # equal-width cells labelled with the bin ranges, so the numbers stay readable with
    # uneven binning; values shown in units of 10^-k so the cell text stays short
    axis = VARIABLES[var]["axis"]
    nb = len(edges) - 1
    xe = np.asarray(edges, dtype=np.float64)

    P = eps.P
    finite = P[np.isfinite(P) & (P > 0)]
    k = int(np.ceil(-np.log10(finite.max()))) if finite.size else 0
    scale = 10.0 ** k
    ztitle = f"SS fraction [10^{{-{k}}}]" if k else "SS fraction"
    h2 = ROOT.TH2D(f"h_P_{tag}", f";{axis} (electron 0);{axis} (electron 1);{ztitle}",
                   nb, 0, nb, nb, 0, nb)
    h2.SetDirectory(0)
    fmt = "{:.0f}" if var == "pt" else "{:.1f}"
    for b in range(nb):
        lab = f"[{fmt.format(xe[b])}, {fmt.format(xe[b + 1])})"
        h2.GetXaxis().SetBinLabel(b + 1, lab)
        h2.GetYaxis().SetBinLabel(b + 1, lab)
    for i in range(nb):
        for j in range(nb):
            if np.isfinite(P[i, j]):
                h2.SetBinContent(i + 1, j + 1, P[i, j] * scale)

    c2 = ROOT.TCanvas(f"c_P_{tag}", "", 900, 800)
    c2.SetLeftMargin(0.21); c2.SetRightMargin(0.16); c2.SetBottomMargin(0.2 if nb > 5 else 0.14)
    if finite.size:
        h2.SetMinimum(0.)
    ROOT.gStyle.SetPaintTextFormat(".2f")
    h2.SetMarkerSize(1.0 if nb > 5 else 1.6)
    h2.GetXaxis().SetLabelSize(0.03 if nb > 5 else 0.04)
    h2.GetYaxis().SetLabelSize(0.03 if nb > 5 else 0.04)
    if nb > 5:
        h2.GetXaxis().LabelsOption("v")
    h2.GetXaxis().SetTitleOffset(2.6 if nb > 5 else 1.4)
    h2.GetYaxis().SetTitleOffset(2.6)
    h2.GetZaxis().SetTitleOffset(1.3)
    h2.Draw("COLZ TEXT")
    txt2 = ROOT.TLatex()
    txt2.SetNDC(); txt2.SetTextSize(0.033)
    txt2.DrawLatex(0.13, 0.92, _selection_label(year, tight_charge))

    for ext in formats:
        c2.SaveAs(os.path.join(outdir, f"{tag}_ss_matrix.{ext}"))
    c2.Close()


# -------------------------------------------------------------- merged plots
YEAR_COLORS = [ROOT.kBlack, ROOT.kRed + 1, ROOT.kAzure + 2, ROOT.kGreen + 2, ROOT.kOrange + 7,
               ROOT.kViolet + 1, ROOT.kCyan + 2, ROOT.kMagenta + 2, ROOT.kGray + 2]
YEAR_MARKERS = [20, 21, 22, 23, 33, 34, 29, 47, 43]


def _graph(x, y, ey):
    a = lambda v: np.ascontiguousarray(v, dtype=np.float64)
    return ROOT.TGraphErrors(len(x), a(x), a(y), a(np.zeros(len(x))), a(ey))


def _year_graph(k, x, y, ey, marker_size):
    """TGraphErrors styled with the k-th year colour/marker."""
    g = _graph(x, y, ey)
    g.SetMarkerStyle(YEAR_MARKERS[k % len(YEAR_MARKERS)])
    g.SetMarkerColor(YEAR_COLORS[k % len(YEAR_COLORS)])
    g.SetLineColor(YEAR_COLORS[k % len(YEAR_COLORS)])
    g.SetMarkerSize(marker_size)
    return g


def plot_merged(outdir, formats=("png", "pdf")):
    """One summary_<var>[_tcN]_flip_rate plot per group: eps of every year on top,
    eps / MC truth below. Points of different years are offset sideways within each bin."""
    groups = load_plot_data(outdir)
    if not groups:
        print(f"no mc_*_plotdata.json in {outdir}: run the per-year step (with this version) first")
        return
    used = {}
    for (var, tc, edges), entries in groups.items():
        base = f"summary_{var}" + (f"_tc{tc}" if tc else "")
        used[base] = used.get(base, 0) + 1
        name = base if used[base] == 1 else f"{base}_binning{used[base]}"   # same var/tc, other edges
        entries.sort(key=lambda d: d["year"])
        _plot_years(name, outdir, entries, list(edges), var, tc, formats)


def _plot_years(name, outdir, entries, edges, var, tight_charge, formats):
    ROOT.gStyle.SetOptStat(0)
    xe = np.asarray(edges, dtype=np.float64)
    nb, ny = len(xe) - 1, len(entries)
    centers, widths = (xe[:-1] + xe[1:]) / 2, np.diff(xe)
    keep = []                                       # ROOT objects must outlive SaveAs

    eps_pts, ratio_pts = [], []
    for k, d in enumerate(entries):
        x = centers + (k - (ny - 1) / 2) * widths * 0.6 / ny
        y, ey = np.array(d["eps"], float), np.array(d["eps_err"], float)
        t, et = np.array(d["truth"], float), np.array(d["truth_err"], float)
        ey = np.nan_to_num(ey)
        ok = np.isfinite(y) & (y > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = y / t
            er = r * np.sqrt((ey / y) ** 2 + (np.nan_to_num(et) / t) ** 2)
        okr = ok & np.isfinite(r) & np.isfinite(er)
        eps_pts.append((x[ok], y[ok], ey[ok]))
        ratio_pts.append((x[okr], r[okr], er[okr]))

    c, top, bot = _make_ratio_canvas(name)

    # top: eps per year
    top.cd()
    frame = ROOT.TH1D(f"frame_{name}", "", nb, xe); frame.SetDirectory(0)
    yall = np.concatenate([p[1] for p in eps_pts]) if eps_pts else np.array([])
    if yall.size:
        top.SetLogy()
        frame.SetMinimum(yall.min() / 3)
        frame.SetMaximum(yall.max() * (30 if ny > 4 else 10))   # room for the legend
    frame.GetYaxis().SetTitle("#varepsilon (charge-flip probability)")
    frame.GetYaxis().SetTitleSize(0.05); frame.GetYaxis().SetTitleOffset(1.3)
    frame.GetXaxis().SetLabelSize(0)
    frame.Draw("AXIS")
    keep.append(frame)

    leg = ROOT.TLegend(0.45, 0.70 if ny > 4 else 0.74, 0.92, 0.88)
    leg.SetBorderSize(0); leg.SetFillStyle(0)
    leg.SetNColumns(2 if ny > 4 else 1)
    for k, (d, (x, y, ey)) in enumerate(zip(entries, eps_pts)):
        if len(x) == 0:
            continue
        g = _year_graph(k, x, y, ey, marker_size=1.1)
        g.Draw("P SAME")
        leg.AddEntry(g, d["year"], "lep")
        keep.append(g)
    leg.Draw()

    for e in xe[1:-1]:                              # bin boundaries, since points are offset
        if yall.size:
            ln = ROOT.TLine(e, frame.GetMinimum(), e, frame.GetMaximum())
            ln.SetLineStyle(3); ln.SetLineColor(ROOT.kGray + 1)
            ln.Draw(); keep.append(ln)

    txt = ROOT.TLatex(); txt.SetNDC(); txt.SetTextSize(0.035)
    txt.DrawLatex(0.16, 0.92, _selection_label(None, tight_charge) + ", #varepsilon from SS-pair fit")

    # bottom: eps / truth per year
    bot.cd()
    rframe = ROOT.TH1D(f"rframe_{name}", "", nb, xe); rframe.SetDirectory(0)
    lo_hi = [(r - er, r + er) for _, rr, ee in ratio_pts for r, er in zip(rr, ee)]
    lo = min([0.8] + [a for a, _ in lo_hi]); hi = max([1.2] + [b for _, b in lo_hi])
    rframe.SetMinimum(max(lo - 0.05, 0.)); rframe.SetMaximum(min(hi + 0.05, 3.))
    _style_ratio_axes(rframe, VARIABLES[var]["axis"])
    rframe.Draw("AXIS")
    keep.append(rframe)
    one = ROOT.TLine(xe[0], 1., xe[-1], 1.); one.SetLineStyle(2); one.Draw(); keep.append(one)
    for k, (x, r, er) in enumerate(ratio_pts):
        if len(x) == 0:
            continue
        g = _year_graph(k, x, r, er, marker_size=0.9)
        g.Draw("P SAME")
        keep.append(g)

    for ext in formats:
        c.SaveAs(os.path.join(outdir, f"{name}_flip_rate.{ext}"))
    c.Close()