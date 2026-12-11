import numpy as np
import os
import ROOT
import argparse
from search_files import SearchFiles
import sys, datetime
from dataclasses import dataclass

from save_results import save_mc_results, merge_eps_csv
from mc_plotting import save_plot_data, plot_results, plot_merged
from variables import VARIABLES

ROOT.gROOT.SetBatch(True)   # canvases are saved, never displayed

searchFiles = SearchFiles()
redirector = 'root://eoscms.cern.ch/'

def nanoGetSampleFiles(path, name):
  _files = searchFiles.searchFiles(path, name, redirector=redirector)
  if len(_files)==0:
    print('zero files found!', path, name)
  return  {name : _files}

from year_samples import MONTECARLO

treeBaseDir = '/eos/cms/store/group/phys_higgs/cmshww/amassiro/HWWNano'

HARD_PROCESS_BIT = 7
PT_MIN = 20.0
Z_MASS = 91.2
Z_WINDOW = 15.0

'''
VARIABLES = {
    "eta": dict(expr="std::abs(Electron_eta[{i}])", label="|eta|", axis="|#eta|",
                default=[0., 1., 1.5, 2.]),
    "pt":  dict(expr="Electron_pt[{i}]", label="pT", axis="p_{T} [GeV]",
                default=[20., 30., 40., 50., 60., 70., 80., 90., 100., 200.]),   # 3 bins; electrons above the last edge are dropped
}
'''

# ----------------------------------------------------------------- dataframe
def load_dataframe(year):
    mc = MONTECARLO[year]
    files = nanoGetSampleFiles(
        os.path.join(treeBaseDir, mc["mcProduction"], mc["mcSteps"]),
        mc["files"],
    )
    return ROOT.RDataFrame("Events", next(iter(files.values())))


def select_ee_events(df, tight_charge=0):
    """Exactly two hard-process electrons at GEN and two at RECO, pT and Z-window cuts,
    optionally Electron_tightCharge >= tight_charge for both electrons (0 = no cut)."""
    df = (
        df
        .Define("hard", f"(GenPart_statusFlags & (1 << {HARD_PROCESS_BIT})) != 0")
        .Define("is_ee_GEN", "Sum(hard && abs(GenPart_pdgId) == 11) == 2")
        .Filter("is_ee_GEN && nElectron == 2", "ee at GEN and RECO")
        .Filter(f"Electron_pt[0] > {PT_MIN} && Electron_pt[1] > {PT_MIN}", "electron pT")
        .Filter(f"abs(mll - {Z_MASS}) < {Z_WINDOW}", "Z window")
    )
    if tight_charge > 0:
        df = df.Filter(f"Electron_tightCharge[0] >= {int(tight_charge)} && "
                       f"Electron_tightCharge[1] >= {int(tight_charge)}",
                       f"tight charge >= {int(tight_charge)}")
    return df


def define_electron_columns(df, var="eta"):
    """Flat per-electron columns, so AsNumpy returns real numpy arrays."""
    for i in (0, 1):
        df = (
            df
            .Define(f"var{i}", VARIABLES[var]["expr"].format(i=i))
            # matched and prompt; && short-circuits so the index is never -1
            .Define(f"good{i}",
                    f"Electron_genPartIdx[{i}] >= 0 && Electron_genPartFlav[{i}] == 1")
            # gen charge = -sign(pdgId)
            .Define(f"flip{i}",
                    f"good{i} && Electron_charge[{i}] != "
                    f"(GenPart_pdgId[Electron_genPartIdx[{i}]] > 0 ? -1 : 1)")
            .Define(f"tc{i}", f"(int)Electron_tightCharge[{i}]")
        )
    return df


# --------------------------------------------------------------------- numpy
@dataclass
class ElectronArrays:
    var: np.ndarray   # (N, 2) float
    good: np.ndarray      # (N, 2) bool
    flip: np.ndarray      # (N, 2) bool
    tc: np.ndarray        # (N, 2) int


def extract_arrays(df):
    quantities = ["var", "good", "flip", "tc"]
    cols = df.AsNumpy([f"{q}{i}" for q in quantities for i in (0, 1)])
    pair = lambda q: np.column_stack([cols[f"{q}0"], cols[f"{q}1"]])
    return ElectronArrays(
        var=pair("var"),
        good=pair("good").astype(bool),
        flip=pair("flip").astype(bool),
        tc=pair("tc"),
    )


# ------------------------------------------------------------------ analysis
@dataclass
class BinResult:
    lo: float
    hi: float
    n_flip: int
    n_total: int
    tc_counts: dict

    @property
    def rate(self):
        return self.n_flip / self.n_total if self.n_total > 0 else np.nan


def flip_rates(arr, edges):
    results = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (arr.var >= lo) & (arr.var < hi)
        flip_in = arr.flip & in_bin
        vals, counts = np.unique(arr.tc[flip_in], return_counts=True)
        results.append(BinResult(
            lo, hi,
            n_flip=int(flip_in.sum()),
            n_total=int((arr.good & in_bin).sum()),
            tc_counts=dict(zip(vals.tolist(), counts.tolist())),
        ))
    return results


def double_flip_fraction(arr):
    n_events = len(arr.flip)
    n_double = int(arr.flip.all(axis=1).sum())
    return n_double, n_events


# ----------------------------------------------------------------------- eps
@dataclass
class EpsResult:
    eps: np.ndarray       # (nb,)   per-electron flip probability in each |eta| bin
    err: np.ndarray       # (nb,)   toy standard deviation (nan if a cell is empty)
    n_pair: np.ndarray    # (nb,nb) events with both electrons prompt+matched, [bin(e0), bin(e1)]
    n_ss: np.ndarray      # (nb,nb) of those, events with exactly one flipped electron

    @property
    def P(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.n_ss / self.n_pair

def eps_toy_errors(n_pair, n_ss, ntoys=1000, seed=12345):
    """Std of eps over binomial toys of the unique (upper-triangle) SS counts."""
    rng = np.random.default_rng(seed)
    nb = n_pair.shape[0]
    iu = np.triu_indices(nb)
    n, p = n_pair[iu], n_ss[iu] / n_pair[iu]
    toys = rng.binomial(n, p, size=(ntoys, len(n)))
    out = np.empty((ntoys, nb))
    for t, row in enumerate(toys):
        P = np.zeros((nb, nb))
        P[iu] = row / n
        P = P + P.T - np.diag(np.diag(P))           # mirror, diagonal once
        out[t] = recover_eps(P)
    return np.nanstd(out, axis=0, ddof=1)


def charge_flip_eps(n_pair, n_ss):
    nb = n_pair.shape[0]
    if (n_pair == 0).any():
        nan = np.full(nb, np.nan)
        return EpsResult(nan, nan.copy(), n_pair, n_ss)
    P = n_ss / n_pair
    return EpsResult(recover_eps(P), eps_toy_errors(n_pair, n_ss), n_pair, n_ss)

def _symmetrize(n):
    """Pool (i,j) and (j,i): the pair is unordered. Diagonal is counted once."""
    return n + n.T - np.diag(np.diag(n))

def pair_counts(arr, edges):
    """Bin the events by (|eta| bin of electron 0, |eta| bin of electron 1).
    Only events with BOTH electrons matched+prompt are used, so that the flip status of the pair is known.
    SS pair = exactly one electron flipped (two flips give an OS pair again)."""
    nb = len(edges) - 1
    ix = np.digitize(arr.var[:, 0], edges) - 1      # [lo, hi) like flip_rates; outside the edges -> -1 or nb
    iy = np.digitize(arr.var[:, 1], edges) - 1
    ok = arr.good.all(axis=1) & (ix >= 0) & (ix < nb) & (iy >= 0) & (iy < nb)
    ss = arr.flip[:, 0] ^ arr.flip[:, 1]
    n_pair = np.zeros((nb, nb), dtype=np.int64)
    n_ss = np.zeros((nb, nb), dtype=np.int64)
    np.add.at(n_pair,   (ix[ok], iy[ok]), 1)
    np.add.at(n_ss,     (ix[ok], iy[ok]), ss[ok].astype(np.int64))
    return _symmetrize(n_pair), _symmetrize(n_ss)

def recover_eps(P):
    """eps_i from the SS fractions P_ij = eps_i + eps_j - 2 eps_i eps_j.
    M_ij = 1 - 2 P_ij = x_i x_j with x = 1 - 2 eps: rank 1, x is its leading eigenvector."""
    P = np.asarray(P, dtype=float)
    if not np.all(np.isfinite(P)):                  # empty cell
        return np.full(P.shape[0], np.nan)
    M = 1 - 2 * P
    M = (M + M.T) / 2                               # symmetrize (e0/e1 are pT-ordered, not eta-ordered)
    w, V = np.linalg.eigh(M)                        # eigenvalues in ascending order
    x = np.sqrt(max(w[-1], 0)) * V[:, -1]
    if x.sum() < 0:                                 # resolve the sign ambiguity
        x = -x
    return (1 - x) / 2

# -------------------------------------------------------------------- output
def print_report(year, bins, n_double, n_events, eps, edges, tight_charge=0, var="eta"):
    lab = VARIABLES[var]["label"]
    print(f"{year}, " + (f"tight charge >= {tight_charge}" if tight_charge else "no tight charge cut"))
    for b in bins:
        tc_str = "/".join(f"{v}:{c}" for v, c in b.tc_counts.items())
        print(f"{b.lo:.1f} <= {lab} < {b.hi:.1f}:  flips = {b.n_flip} (tc {tc_str}),  "
              f"electrons = {b.n_total},  rate = {b.rate:.4f}")
    frac = n_double / n_events if n_events else np.nan
    print(f"double charge-flip events: {n_double} / {n_events} = {frac:.4f}")
    nb = len(edges) - 1
    print(f"SS pairs / pairs per ({lab}_0, {lab}_1) bin (unordered, pooled):")
    for i in range(nb):
        for j in range(nb):
            print(f"  [{edges[i]:.1f},{edges[i+1]:.1f}) x [{edges[j]:.1f},{edges[j+1]:.1f}):  "
                  f"{eps.n_ss[i, j]:>6} / {eps.n_pair[i, j]:>8}  = {eps.P[i, j]:.5f}")
    for k in range(nb):
        print(f"eps_{k}  {edges[k]:.1f} <= {var} < {edges[k+1]:.1f}:  {eps.eps[k]:.5f} +- {eps.err[k]:.5f}")
    print()

'''
# --------------------------------------------------------------------- plots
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


def truth_rate(bins):
    """Per-electron MC-truth flip rate and its binomial error, per bin."""
    rate = np.array([b.rate for b in bins], dtype=float)
    n_el = np.array([b.n_total for b in bins], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate_err = np.sqrt(rate * (1 - rate) / n_el)
    return rate, rate_err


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


def plot_results(tag, outdir, bins, eps, edges, var="eta", year="", tight_charge=0,
                 formats=("png", "pdf")):
    """Save two plots in outdir:
      <tag>_flip_rate : truth-level per-electron flip rate vs eps from SS pairs, with ratio pad
      <tag>_ss_matrix : SS fraction P_ij per (bin of e0, bin of e1)"""
    os.makedirs(outdir, exist_ok=True)
    ROOT.gStyle.SetOptStat(0)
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

    c = ROOT.TCanvas(f"c_rate_{tag}", "", 800, 800)
    top = ROOT.TPad(f"top_{tag}", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad(f"bot_{tag}", "", 0, 0, 1, 0.3)
    for p in (top, bot):
        ROOT.SetOwnership(p, False)                 # the canvas deletes its pads
        p.SetLeftMargin(0.14); p.SetRightMargin(0.05)
    top.SetBottomMargin(0.02)
    bot.SetTopMargin(0.03); bot.SetBottomMargin(0.33)
    top.Draw(); bot.Draw()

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
    ratio.GetYaxis().SetTitle("#varepsilon / truth")
    ratio.GetYaxis().SetNdivisions(505)
    ratio.GetXaxis().SetTitle(axis)
    for ax in (ratio.GetXaxis(), ratio.GetYaxis()):
        ax.SetLabelSize(0.11); ax.SetTitleSize(0.12)
    ratio.GetYaxis().SetTitleOffset(0.55); ratio.GetXaxis().SetTitleOffset(1.1)
    ratio.Draw("E1")
    one = ROOT.TLine(xe[0], 1., xe[-1], 1.)
    one.SetLineStyle(2)
    one.Draw()

    for ext in formats:
        c.SaveAs(os.path.join(outdir, f"{tag}_flip_rate.{ext}"))
    c.Close()

    # ---- SS fraction matrix
    # equal-width cells labelled with the bin ranges, so the numbers stay readable with
    # uneven binning; values shown in units of 10^-k so the cell text stays short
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


def load_plot_data(outdir):
    """Group the per-year *_plotdata.json files by (variable, tight charge, edges):
    only results with the same binning can share an axis."""
    groups = {}
    for path in sorted(glob.glob(os.path.join(outdir, "mc_*_plotdata.json"))):
        with open(path) as f:
            d = json.load(f)
        groups.setdefault((d["var"], d["tight_charge"], tuple(d["edges"])), []).append(d)
    return groups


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

    c = ROOT.TCanvas(f"c_{name}", "", 800, 800)
    top = ROOT.TPad(f"top_{name}", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad(f"bot_{name}", "", 0, 0, 1, 0.3)
    for p in (top, bot):
        ROOT.SetOwnership(p, False)
        p.SetLeftMargin(0.14); p.SetRightMargin(0.05)
    top.SetBottomMargin(0.02)
    bot.SetTopMargin(0.03); bot.SetBottomMargin(0.33)
    top.Draw(); bot.Draw()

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
        g = _graph(x, y, ey)
        g.SetMarkerStyle(YEAR_MARKERS[k % len(YEAR_MARKERS)])
        g.SetMarkerColor(YEAR_COLORS[k % len(YEAR_COLORS)])
        g.SetLineColor(YEAR_COLORS[k % len(YEAR_COLORS)])
        g.SetMarkerSize(1.1)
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
    rframe.GetYaxis().SetTitle("#varepsilon / truth")
    rframe.GetYaxis().SetNdivisions(505)
    rframe.GetXaxis().SetTitle(VARIABLES[var]["axis"])
    for ax in (rframe.GetXaxis(), rframe.GetYaxis()):
        ax.SetLabelSize(0.11); ax.SetTitleSize(0.12)
    rframe.GetYaxis().SetTitleOffset(0.55); rframe.GetXaxis().SetTitleOffset(1.1)
    rframe.Draw("AXIS")
    keep.append(rframe)
    one = ROOT.TLine(xe[0], 1., xe[-1], 1.); one.SetLineStyle(2); one.Draw(); keep.append(one)
    for k, (x, r, er) in enumerate(ratio_pts):
        if len(x) == 0:
            continue
        g = _graph(x, r, er)
        g.SetMarkerStyle(YEAR_MARKERS[k % len(YEAR_MARKERS)])
        g.SetMarkerColor(YEAR_COLORS[k % len(YEAR_COLORS)])
        g.SetLineColor(YEAR_COLORS[k % len(YEAR_COLORS)])
        g.SetMarkerSize(0.9)
        g.Draw("P SAME")
        keep.append(g)

    for ext in formats:
        c.SaveAs(os.path.join(outdir, f"{name}_flip_rate.{ext}"))
    c.Close()
'''


# ---------------------------------------------------------------------- main

def process_year(year, edges, var="eta",show_cutflow=False, tight_charge=0):
    df = define_electron_columns(select_ee_events(load_dataframe(year), tight_charge), var)
    cutflow = df.Report() if show_cutflow else None   # book before the event loop runs
    arr = extract_arrays(df)                          # triggers the event loop
    if cutflow is not None:
        cutflow.Print()
    eps = charge_flip_eps(*pair_counts(arr, edges))
    return flip_rates(arr, edges), *double_flip_fraction(arr), eps


# - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data-driven charge mis-identification rate calculation")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--var", choices=list(VARIABLES), default="eta", help="variable to bin the flip rate in")
    parser.add_argument("--edges", "--eta-edges", dest="edges", type=float, nargs="+", default=None, help="bin edges, increasing (default: per variable, see VARIABLES)")
    parser.add_argument("--outdir", default=None, help="output directory (default: mc_flip)")
    parser.add_argument("--no-plots", action="store_true", help="do not save the flip-rate and SS-matrix plots")
    parser.add_argument("--year", default=None, help="only this year (e.g. 2024)")
    parser.add_argument("--run",  default=None, help="only this run/dataset tag (e.g. Run2024H-Prompt-v1)")
    parser.add_argument("--tight-charge", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2],
                        metavar="{0,1,2}",
                        help="require Electron_tightCharge >= N for both electrons. "
                             "Not passed: 0 (no cut). Passed without value: 2. Passed with a value: that value")
    parser.add_argument("--merge", action="store_true",
                        help="merge the per-year <tag>_flip.csv files in --outdir into summary_flip.csv and exit")
    args = parser.parse_args()

    args.edges = args.edges or VARIABLES[args.var]["default"]
    if len(args.edges) < 2 or np.any(np.diff(args.edges) <= 0):
        parser.error("--edges needs at least two strictly increasing values")
    
    ROOT.EnableImplicitMT()

    outdir = args.outdir or "mc_flip"

    if args.merge:
        merge_eps_csv(outdir)
        if not args.no_plots:
            plot_merged(outdir)
        sys.exit(0)

    var_suffix = f"_{args.var}"
    tc_suffix = f"_tc{args.tight_charge}" if args.tight_charge else ""

    years = list(MONTECARLO.keys()) if args.year is None else [args.year]
    for year in years:
        bins, n_double, n_events, eps = process_year(year, args.edges, args.var, tight_charge=args.tight_charge)
        print_report(year, bins, n_double, n_events, eps, args.edges, args.tight_charge, args.var)
        mc = MONTECARLO[year]
        tag = f"mc_{year}{var_suffix}{tc_suffix}"
        save_mc_results(
            tag=tag, outdir=outdir,
            bins=bins, n_double=n_double, n_events=n_events, eps=eps,
            meta=dict(year=year, variable=args.var, tight_charge=args.tight_charge, edges=args.edges,
                      mc_production=mc["mcProduction"], mc_steps=mc["mcSteps"], mc_files=mc["files"],
                      hard_process_bit=HARD_PROCESS_BIT, pt_min=PT_MIN, z_mass=Z_MASS, z_window=Z_WINDOW,
                      root_version=ROOT.gROOT.GetVersion(),
                      date=datetime.datetime.now().isoformat(timespec="seconds"), argv=sys.argv))
        save_plot_data(tag, outdir, bins, eps, args.edges, args.var, year, args.tight_charge)
        if not args.no_plots:
            plot_results(tag, outdir, bins, eps, args.edges, var=args.var,
                         year=year, tight_charge=args.tight_charge)