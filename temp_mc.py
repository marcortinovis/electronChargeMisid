import numpy as np
import os
import ROOT
import argparse
from search_files import SearchFiles
import sys, datetime
from dataclasses import dataclass

from save_results import save_mc_results, merge_eps_csv
from plotting import save_plot_data, plot_results, plot_merged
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