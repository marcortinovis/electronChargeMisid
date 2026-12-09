import time
import numpy as np
import os
import ROOT
import argparse
from search_files import SearchFiles
import json, csv, sys, datetime
ROOT.gROOT.SetBatch(True)   # canvases are saved, never displayed
import subprocess
from dataclasses import dataclass

from save_results import save_results, EPS_CSV_HEADER

searchFiles = SearchFiles()
redirector = 'root://eoscms.cern.ch/'

def nanoGetSampleFiles(path, name):
  _files = searchFiles.searchFiles(path, name, redirector=redirector)
  if len(_files)==0:
    print('zero files found!', path, name)
  return  {name : _files}

from year_samples import MONTECARLO

treeBaseDir = '/eos/cms/store/group/phys_higgs/cmshww/amassiro/HWWNano'

SIGNALS = ("voigt", "dcb", "bwdcb")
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


def select_ee_events(df):
    """Exactly two hard-process electrons at GEN and two at RECO, pT and Z-window cuts."""
    return (
        df
        .Define("hard", f"(GenPart_statusFlags & (1 << {HARD_PROCESS_BIT})) != 0")
        .Define("is_ee_GEN", "Sum(hard && abs(GenPart_pdgId) == 11) == 2")
        .Filter("is_ee_GEN && nElectron == 2", "ee at GEN and RECO")
        .Filter(f"Electron_pt[0] > {PT_MIN} && Electron_pt[1] > {PT_MIN}", "electron pT")
        .Filter(f"abs(mll - {Z_MASS}) < {Z_WINDOW}", "Z window")
    )


def define_electron_columns(df):
    """Flat per-electron columns, so AsNumpy returns real numpy arrays."""
    for i in (0, 1):
        df = (
            df
            .Define(f"abs_eta{i}", f"std::abs(Electron_eta[{i}])")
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
    abs_eta: np.ndarray   # (N, 2) float
    good: np.ndarray      # (N, 2) bool
    flip: np.ndarray      # (N, 2) bool
    tc: np.ndarray        # (N, 2) int


def extract_arrays(df):
    quantities = ["abs_eta", "good", "flip", "tc"]
    cols = df.AsNumpy([f"{q}{i}" for q in quantities for i in (0, 1)])
    pair = lambda q: np.column_stack([cols[f"{q}0"], cols[f"{q}1"]])
    return ElectronArrays(
        abs_eta=pair("abs_eta"),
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
        in_bin = (arr.abs_eta >= lo) & (arr.abs_eta < hi)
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


# -------------------------------------------------------------------- output
def print_report(year, bins, n_double, n_events):
    print(year)
    for b in bins:
        tc_str = "/".join(f"{v}:{c}" for v, c in b.tc_counts.items())
        print(f"{b.lo:.1f} <= |eta| < {b.hi:.1f}:  flips = {b.n_flip} (tc {tc_str}),  "
              f"electrons = {b.n_total},  rate = {b.rate:.4f}")
    frac = n_double / n_events if n_events else np.nan
    print(f"double charge-flip events: {n_double} / {n_events} = {frac:.4f}\n")


# ---------------------------------------------------------------------- main
def process_year(year, eta_edges, show_cutflow=False):
    df = define_electron_columns(select_ee_events(load_dataframe(year)))
    cutflow = df.Report() if show_cutflow else None   # book before the event loop runs
    arr = extract_arrays(df)                          # triggers the event loop
    if cutflow is not None:
        cutflow.Print()
    return flip_rates(arr, eta_edges), *double_flip_fraction(arr)


# - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data-driven charge mis-identification rate calculation")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--eta-edges", type=float, nargs="+", default=[0., 1., 1.5, 2.], help="|eta| bin edges, in increasing order")
    parser.add_argument("--outdir", default="data_fit_results")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--signal", choices=SIGNALS, default="voigt",
                        help="signal shape: voigt, dcb (double-sided Crystal Ball), bwdcb (Breit-Wigner x DCB, FFT convolution)")
    parser.add_argument("--year", default=None, help="only this year (e.g. 2024)")
    parser.add_argument("--run",  default=None, help="only this run/dataset tag (e.g. Run2024H-Prompt-v1)")
    args = parser.parse_args()

    if len(args.eta_edges) < 2 or np.any(np.diff(args.eta_edges) <= 0):
        parser.error("--eta-edges needs at least two strictly increasing values")
    
    ROOT.EnableImplicitMT()

    years = MONTECARLO.keys() if args.year is None else args.year
    for year in years:
        bins, n_double, n_events = process_year(year, args.eta_edges)
        print_report(year, bins, n_double, n_events)