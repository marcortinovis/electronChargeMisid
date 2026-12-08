import time
import numpy as np
import os
import ROOT
import argparse
from search_files import SearchFiles
import json, csv, sys, datetime
ROOT.gROOT.SetBatch(True)   # canvases are saved, never displayed
import subprocess

from save_results import save_results, EPS_CSV_HEADER

searchFiles = SearchFiles()
redirector = 'root://eoscms.cern.ch/'

def nanoGetSampleFiles(path, name):
  _files = searchFiles.searchFiles(path, name, redirector=redirector)
  if len(_files)==0:
    print('zero files found!', path, name)
  return  {name : _files}

montecarlo = {
    '2022'      : {
        'mcProduction'  : 'Summer22_130x_nAODv12_Full2022v12__old',
        'mcSteps'       : 'MCl2loose2022v12__MCCorr2022v12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2022EE'    : {
        'mcProduction'  : 'Summer22EE_130x_nAODv12_Full2022v12__old',
        'mcSteps'       : 'MCl2loose2022EEv12__MCCorr2022EEv12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2023'      : {
        'mcProduction'  : 'Summer23_130x_nAODv12_Full2023v12__old',
        'mcSteps'       : 'MCl2loose2023v12__MCCorr2023v12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2023BPix'  : {
        'mcProduction'  : 'Summer23BPix_130x_nAODv12_Full2023BPixv12__old',
        'mcSteps'       : 'MCl2loose2023BPixv12__MCCorr2023BPixv12JetScaling__l2tight',
        'files'         : 'DYto2L-2Jets_MLL-50',
    },
    '2024'      : {
        'mcProduction'  : 'Summer24_150x_nAODv15_Full2024v15__old',
        'mcSteps'       : 'MCl2loose2024v15__MCCorr2024v15__JERFrom23BPix__l2tight',
        'files'         : 'DYto2E-2Jets_MLL-10to50',
    },
}

treeBaseDir = '/eos/cms/store/group/phys_higgs/cmshww/amassiro/HWWNano'

SIGNALS = ("voigt", "dcb", "bwdcb")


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

    #######

    if len(args.eta_edges) < 2 or np.any(np.diff(args.eta_edges) <= 0):
        raise ValueError("--eta-edges needs at least two strictly increasing values")

    # keep the default (voigt) tag unchanged so existing results are not renamed
    tag_suffix = "" if args.signal == "voigt" else f"_{args.signal}"

    for year in montecarlo.keys() if args.year is None else args.year:
        files_y = nanoGetSampleFiles(
            os.path.join(treeBaseDir, montecarlo[year]['mcProduction'], montecarlo[year]['mcSteps']),
            montecarlo[year]['files']
        )
        files_y = next(iter(files_y.values()))

        try:
            #####################################################################

            ROOT.EnableImplicitMT()

            df = ROOT.RDataFrame("Events", files_y)

            # hard-process mask (bit 7 = isHardProcess)
            df = df.Define("hard", "(GenPart_statusFlags & (1 << 7)) != 0")
            df = (
                df
                .Define("is_ee_GEN",   "Sum(hard && abs(GenPart_pdgId) == 11) == 2")
                .Define("is_ee_RECO",  "nElectron == 2")
                .Define("is_ee_AND",   "is_ee_GEN && is_ee_RECO")
                .Define("is_ee_OR",   "is_ee_GEN || is_ee_RECO")
            )

            # n_gen =     df.Filter("is_ee_GEN").Count()
            # n_reco =    df.Filter("is_ee_RECO").Count()
            # n_and =     df.Filter("is_ee_AND").Count()
            # n_or =      df.Filter("is_ee_OR").Count()
            # print(year, n_gen.GetValue(), n_reco.GetValue(), n_and.GetValue(), n_or.GetValue())
            # print(year, n_or.GetValue()-n_gen.GetValue(), n_or.GetValue()-n_reco.GetValue(), n_or.GetValue()-n_and.GetValue(), n_or.GetValue()-n_or.GetValue())

            df_ee = df.Filter("is_ee_AND")

            df_ee = (
                df_ee
                # ak.all(Electron_pt[:, :2] > 20, axis=-1)   (True if there are no electrons)
                .Define("mask_pt", "(Electron_pt.size() < 1 || Electron_pt[0] > 20) && (Electron_pt.size() < 2 || Electron_pt[1] > 20)")
                .Define("mask_Z", "abs(mll-91.2)<15")
            )

            df_fin = df_ee.Filter("mask_pt && mask_Z")

            df_fin = (
                df_fin
                # ak.sum(Electron_charge, axis=-1) != 0
                .Define("ss", "ROOT::VecOps::Sum(Electron_charge) != 0")
                # abs(Electron_eta) of the first two electrons
                .Define("abs_eta0", "Electron_eta.size() > 0 ? std::abs(Electron_eta[0]) : -1.f")
                .Define("abs_eta1", "Electron_eta.size() > 1 ? std::abs(Electron_eta[1]) : -1.f")
            )

            cols = df_fin.AsNumpy(["nElectron", "mll", "ss", "abs_eta0", "abs_eta1",
                                'Electron_genPartIdx', 'Electron_genPartFlav', 'GenPart_pdgId', 'Electron_charge', 'Electron_tightCharge'])
            nElectron = cols["nElectron"]
            mll = cols["mll"]
            ss = cols["ss"]

            abs_eta = np.column_stack([cols["abs_eta0"], cols["abs_eta1"]])   # (N, 2): exactly 2 electrons per selected event

            x_eta = abs_eta[:, 0]
            y_eta = abs_eta[:, 1]

            xedges = eta_edges
            yedges = eta_edges

            # bin indices (0-based; -1 or nx/ny means out of range)
            ix = np.digitize(x_eta, xedges) - 1
            iy = np.digitize(y_eta, yedges) - 1

            nx, ny = len(xedges) - 1, len(yedges) - 1
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

            # one flat region id per entry
            region = np.where(valid, ix * ny + iy, -1)

            # to go back: ix, iy = np.divmod(r, ny)

            region_pairs = {i: divmod(i, ny) for i in range(nx * ny)}









            print(year)

            matched = cols["Electron_genPartIdx"] >= 0
            prompt  = (cols["Electron_genPartFlav"] == 1)
            good = matched & prompt

            gen_pdg    = cols["GenPart_pdgId"][cols["Electron_genPartIdx"]]
            gen_charge = -np.sign(gen_pdg)
            is_chargeflip = good & (cols["Electron_charge"] != gen_charge)

            for lo, hi in zip(eta_edges[:-1], eta_edges[1:]):
                in_bin  = (abs_eta >= lo) & (abs_eta < hi)
                is_and_in = is_chargeflip & in_bin
                tight_charges = np.unique(ak.flatten(cols["Electron_tightCharge"][is_and_in]), return_counts=True)[1]
                n_flip  = ak.sum(is_and_in)
                n_total = ak.sum(good & in_bin)
                rate    = n_flip / n_total if n_total > 0 else np.nan
                print(f"{lo:.1f} <= |eta| < {hi:.1f}:  flips = {n_flip} (tc:{'/'.join([f'{tc:02d}' for tc in tight_charges])}),  electrons = {n_total},  rate = {rate:.4f}")

            n_events = len(is_chargeflip)
            n_double = ak.sum(ak.all(is_chargeflip, axis=-1))   # both electrons flipped
            print(f"double charge-flip events: {n_double} / {n_events} = {n_double / n_events:.4f}")

            print()

            #####################################################################
            
        except ValueError as e:
            parser.error(str(e))