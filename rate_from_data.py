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

data = {
    '2022'      : {
        'dataReco': 'Run2022_ReReco_nAODv12_Full2022v12__old',
        'dataSteps': 'DATAl2loose2022v12__l2loose',
        'DataRun': [['C', 'Run2022C-ReReco-v1'], ['D', 'Run2022D-ReReco-v1']],
        'DataSets': ['EGamma'], 
    },
    '2022EE'    : {
        'dataReco': 'Run2022EE_Prompt_nAODv12_Full2022v12__old',
        'dataSteps': 'DATAl2loose2022EEv12__l2loose',
        'DataRun': [['E', 'Run2022E-Prompt-v1'], ['F', 'Run2022F-Prompt-v1'], ['G', 'Run2022G-Prompt-v1']],
        'DataSets': ['EGamma'],
    },
    '2023'      : {
        'dataReco': 'Run2023_Prompt_nAODv12_Full2023v12__old',
        'dataSteps': 'DATAl2loose2023v12__l2loose',
        'DataRun': [['Cv1', 'Run2023C-Prompt-v1'], ['Cv2', 'Run2023C-Prompt-v2'], ['Cv3', 'Run2023C-Prompt-v3'], ['Cv4', 'Run2023C-Prompt-v4']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2023BPix'  : {
        'dataReco': 'Run2023BPix_Prompt_nAODv12_Full2023BPixv12__old',
        'dataSteps': 'DATAl2loose2023BPixv12__l2loose',
        'DataRun': [['Dv1', 'Run2023D-Prompt-v1'], ['Dv2', 'Run2023D-Prompt-v2']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2024'      : {
        'dataReco': 'Run2024_ReRecoCDE_PromptFGHI_nAODv15_Full2024v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2024v15__l2loose',
        'DataRun': [['C', 'Run2024C-ReReco-v1'], ['D', 'Run2024D-ReReco-v1'], ['E', 'Run2024E-ReReco-v1'], ['F', 'Run2024F-Prompt-v1'], ['G', 'Run2024G-Prompt-v1'], ['H', 'Run2024H-Prompt-v1'], ['Iv1', 'Run2024I-Prompt-v1'], ['Iv2', 'Run2024I-Prompt-v2']],
        'DataSets': ['EGamma0', 'EGamma1'],
    },
    '2025'      : {
        'dataReco': 'Run2025_PromptCDEFG_nAODv15_Full2025v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2025v15__l2loose',
        'DataRun': [['C', 'Run2025C-Prompt-v1'], ['C', 'Run2025C-Prompt-v2'], ['D', 'Run2025D-Prompt-v1'], ['E', 'Run2025E-Prompt-v1'], ['F', 'Run2025F-Prompt-v1'], ['F', 'Run2025F-Prompt-v2'], ['G', 'Run2025G-Prompt-v1']],
        'DataSets': ['EGamma0', 'EGamma1', 'EGamma2', 'EGamma3'],
    },
    '2026'      : {
        'dataReco': 'Run2026_PromptBD_nAODv15_Full2026v15_EGamma__old', # specific for EGamma
        'dataSteps': 'DATAl2loose2026v15__l2loose',
        'DataRun': [['B', 'Run2026B-Prompt-v1'], ['D', 'Run2026D-Prompt-v1']],
        'DataSets': ['EGamma0', 'EGamma1', 'EGamma2', 'EGamma3', 'EGamma4', 'EGamma5'],
    },
}

treeBaseDir = '/eos/cms/store/group/phys_higgs/cmshww/amassiro/HWWNano'

MZ = 91.1876      # GeV, PDG (fixed Breit-Wigner mean for the "bwdcb" signal)
GAMMA_Z = 2.4955  # GeV, PDG
lo, hi = 91.2 - 15, 91.2 + 15
FIT_LO, FIT_HI = 80.2, 100.2   # fit range, must lie inside (lo, hi)
SAMPLES = ("ss", "os")

# signal models: "voigt" (default), "dcb" (double-sided Crystal Ball), "bwdcb" (Breit-Wigner (x) DCB, FFT convolution)
SIGNALS = ("voigt", "dcb", "bwdcb")
DCB_TAILS = ["alpha_L", "n_L", "alpha_R", "n_R"]
SIGMA_START = {"voigt": 3.0, "dcb": 2.0, "bwdcb": 1.5}

# FFT convolution settings (bwdcb only)
FFT_NBINS = 2000        # number of bins of the "cache" binning used by RooFFTConvPdf (0.01 GeV over 20 GeV)
FFT_BUFFER = 0.5        # buffer fraction on each side of the fit range (limits periodic-boundary wrap-around)

SHARING = {                      # R is gone, eps are named explicitly below
    "N_sig": "region",           # total (SS+OS) signal yield in the region
    "N_bkg": "sample_region",
    "mu":    "sample_region",
    "dm":    "sample_region",    # bwdcb: shift of the DCB resolution function
    "sigma": "sample_region",
    "tau":   "sample_region",
    "alpha_L": "region", "n_L": "region", # I think "region" is a reasonable compromise
    "alpha_R": "region", "n_R": "region", #
}

LIMITS = {
    "N_sig": (0, None), "N_bkg": (0, None),
    "eps": (0, 0.5), "eps_a": (0, 0.5), "eps_b": (0, 0.5),
    "mu": (80, 100), "dm": (-5, 5), "sigma": (0.1, 15), "tau": (-0.3, 0.3),
    "alpha_L": (0.1, 10), "alpha_R": (0.1, 10),
    "n_L": (1.01, 100),   "n_R": (1.01, 100),
}

def par_name(base, sample, region, region_pairs):
    a, b = region_pairs[region]
    if base in ("eps", "eps_a"):
        return f"eps_{a}"
    if base == "eps_b":
        return f"eps_{b}"
    return {
        "global":        base,
        "sample":        f"{base}_{sample}",
        "region":        f"{base}_r{region}",
        "sample_region": f"{base}_{sample}_r{region}",
    }[SHARING[base]]


def param_bases(diag, signal="voigt"):
    """parameter list of the model (both leptons in the same bin: only one eps parameter)"""
    eps = ["eps"] if diag else ["eps_a", "eps_b"]
    core = ["dm"] if signal == "bwdcb" else ["mu"]          # bwdcb: BW mean is fixed to MZ, DCB carries the shift
    tails = DCB_TAILS if signal in ("dcb", "bwdcb") else []
    return ["N_sig"] + eps + ["N_bkg"] + core + ["sigma", "tau"] + tails


class JointFit:
    def __init__(self, mll, region, is_ss, region_pairs, signal="voigt"):
        """1D numpy arrays of equal length, aligned event by event."""
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
        self.signal = signal
        self.region_pairs = region_pairs 
        in_range = (mll > FIT_LO) & (mll < FIT_HI)
        masks = {"ss": is_ss, "os": ~is_ss}

        self.info = {}   # full name -> (base, sample, region)
        self.data = {}   # (sample, region) -> events
        self.data_wide = {}   # (sample, region) -> events in the full (lo, hi) window, for plots only
        self.pars = {}   # full name -> RooRealVar
        self.keep = []   # RooFit objects must stay alive on the python side
        self.pdfs = {}       # (sample, region) -> RooAddPdf
        self.datasets = {}   # (sample, region) -> RooDataSet
        self.comps = {}      # (sample, region) -> (signal pdf, expo, n_sig)
        self.start = {}      # parameter name -> start value

        for i in range(len(region_pairs)):
            a, b = region_pairs[i]
            for sample in SAMPLES:
                self.data[sample, i] = mll[in_range & masks[sample] & (region == i)]
                self.data_wide[sample, i] = mll[masks[sample] & (region == i)]
                for base in param_bases(a == b, self.signal):
                    self.info[par_name(base, sample, i, region_pairs)] = (base, sample, i)

        # parameters (start values + limits)
        for name, (base, sample, reg) in self.info.items():
            v = ROOT.RooRealVar(name, name, self._start_value(name, base, sample, reg))
            v.setConstant(False)
            self.start[name] = v.getVal()
            vmin, vmax = LIMITS[base]
            if vmax is None:
                v.setMin(vmin)
            else:
                v.setRange(vmin, vmax)
            self.pars[name] = v

        # model + data for each (sample, region); the total cost is the sum of the extended NLLs (CostSum)
        self.x = ROOT.RooRealVar("mll", "mll", FIT_LO, FIT_HI)
        if self.signal == "bwdcb":
            self.x.setBins(FFT_NBINS, "cache")     # fine binning used internally by RooFFTConvPdf
        self.gamma_z = ROOT.RooRealVar("gamma_z", "gamma_z", GAMMA_Z)
        self.gamma_z.setConstant(True)
        self.m_z = ROOT.RooRealVar("m_z", "m_z", MZ)
        self.m_z.setConstant(True)

        nlls = ROOT.RooArgList()
        for i in range(len(region_pairs)):
            a, b = region_pairs[i]
            for sample in SAMPLES:
                nlls.add(self._make_nll(sample, i, diag=(a == b)))
        self.cost = ROOT.RooAddition("cost", "cost", nlls)
        self.nlls = nlls

    def _make_signal_pdf(self, p, tag):
        """signal shape: Voigtian | double-sided Crystal Ball | Breit-Wigner (x) double-sided Crystal Ball"""
        if self.signal == "voigt":
            # width = FWHM = GAMMA_Z
            return ROOT.RooVoigtian(f"voigt_{tag}", "", self.x, p("mu"), self.gamma_z, p("sigma"))

        tails = (p("alpha_L"), p("n_L"), p("alpha_R"), p("n_R"))
        if self.signal == "dcb":
            # effective shape: mu and sigma absorb the Z natural width
            return ROOT.RooCrystalBall(f"dcb_{tag}", "", self.x, p("mu"), p("sigma"), *tails)

        # bwdcb: fixed-parameter Breit-Wigner (physics) convolved with a DCB resolution (detector)
        bw  = ROOT.RooBreitWigner(f"bw_{tag}", "", self.x, self.m_z, self.gamma_z)   # width = FWHM
        res = ROOT.RooCrystalBall(f"res_{tag}", "", self.x, p("dm"), p("sigma"), *tails)
        conv = ROOT.RooFFTConvPdf(f"bwdcb_{tag}", "", self.x, bw, res)
        conv.setBufferFraction(FFT_BUFFER)
        self.keep += [bw, res]
        return conv

    def _make_nll(self, sample, i, diag):
        p = lambda base: self.pars[par_name(base, sample, i, self.region_pairs)]
        tag = f"{sample}_r{i}"

        # signal pdf (see _make_signal_pdf), background: truncated exponential tau*exp(-tau*(x-lo))/...
        sig_pdf = self._make_signal_pdf(p, tag)
        neg_tau = ROOT.RooFormulaVar(f"neg_tau_{tag}", "-@0", ROOT.RooArgList(p("tau")))
        expo = ROOT.RooExponential(f"expo_{tag}", "", self.x, neg_tau)

        # signal yield: N_sig * frac(eps_a, eps_b),  frac = SS fraction (ss) or 1 - SS fraction (os)
        if diag:
            f = "(2*@1-2*@1*@1)"
            args = ROOT.RooArgList(p("N_sig"), p("eps"))
        else:
            f = "(@1+@2-2*@1*@2)"
            args = ROOT.RooArgList(p("N_sig"), p("eps_a"), p("eps_b"))
        expr = f"@0*{f}" if sample == "ss" else f"@0*(1-{f})"
        n_sig = ROOT.RooFormulaVar(f"n_sig_{tag}", expr, args)

        # extended pdf: n_sig * fs + n_bkg * fb
        pdf = ROOT.RooAddPdf(f"pdf_{tag}", "", ROOT.RooArgList(sig_pdf, expo), ROOT.RooArgList(n_sig, p("N_bkg")))

        data = ROOT.RooDataSet.from_numpy(
            {"mll": np.asarray(self.data[sample, i], dtype=np.float64)}, [self.x], name=f"data_{tag}"
        )
        nll = pdf.createNLL(data, ROOT.RooFit.Extended(True), ROOT.RooFit.Offset("initial")) ###

        self.pdfs[sample, i] = pdf
        self.datasets[sample, i] = data
        self.comps[sample, i] = (sig_pdf, expo, n_sig)
        self.keep += [sig_pdf, neg_tau, expo, args, n_sig, pdf, data, nll]
        return nll

    def _start_value(self, name, base, sample, region):
        if base.startswith("eps"):
            k = int(name.split("_")[1])
            d = next(i for i, p in self.region_pairs.items() if p == (k, k))   # region (k,k)
            n_ss, n_os = len(self.data["ss", d]), len(self.data["os", d])
            return 0.5 * n_ss / max(n_ss + n_os, 1)      # f ≈ 2·eps for small eps
        return {
            "N_sig": 0.9 * (len(self.data["ss", region]) + len(self.data["os", region])),
            "N_bkg": 0.1 * len(self.data[sample, region]),
            "mu": 91.0, "dm": 0.0, "sigma": SIGMA_START[self.signal], "tau": 0.02,
            "alpha_L": 1.5, "n_L": 5.0, "alpha_R": 1.5, "n_R": 5.0,
        }[base]

    def minuit(self):
        return ROOT.RooMinimizer(self.cost)


def new_minimizer(fit, verbose, strategy=2):
    m = fit.minuit()                 # a new RooMinimizer picks up the current set of floating parameters
    m.setErrorLevel(0.5)
    if not verbose:
        m.setPrintLevel(-1)
    m.setStrategy(strategy)
    return m


def freeze_shapes(fit):
    """stage 2 of --two-stage: only N_sig, N_bkg and eps stay floating"""
    for n, v in fit.pars.items():
        base = fit.info[n][0]
        if not (base in ("N_sig", "N_bkg") or base.startswith("eps")):
            v.setConstant(True)




# # # run # # #

def run_fit(files, eta_edges=(0., 1., 1.5, 2.), verbose=False,
            tag="fit", outdir=None, meta=None, make_plots=True, signal="voigt",
            two_stage=False):
    meta = dict(meta or {})
    start_time = time.perf_counter()
    print(f"[{tag}] signal model: {signal}")

    #files = [f"data_24H/nanoLatino_EGamma0_Run2024H-Prompt-v1__part{i}.root" for i in range(137+1)]
    # load
    df = ROOT.RDataFrame("Events", files)
    
    df = (
        df
        # ak.all(Electron_pt[:, :2] > 20, axis=-1)   (True if there are no electrons)
        .Define("mask_pt", "(Electron_pt.size() < 1 || Electron_pt[0] > 20) && (Electron_pt.size() < 2 || Electron_pt[1] > 20)")
        # ak.sum(Electron_charge, axis=-1) != 0
        .Define("ss", "ROOT::VecOps::Sum(Electron_charge) != 0")
        # abs(Electron_eta) of the first two electrons
        .Define("abs_eta0", "Electron_eta.size() > 0 ? std::abs(Electron_eta[0]) : -1.f")
        .Define("abs_eta1", "Electron_eta.size() > 1 ? std::abs(Electron_eta[1]) : -1.f")
    )


    cols = df.AsNumpy(["nElectron", "mll", "mask_pt", "ss", "abs_eta0", "abs_eta1"])
    nElectron = cols["nElectron"]
    mll = cols["mll"]
    mask_pt = cols["mask_pt"]
    ss_all = cols["ss"]


    # # # masks # # #

    mask_2e = nElectron == 2
    mask_Z = abs(mll - 91.2) < 15.
    mask = mask_2e & mask_pt & mask_Z

    if verbose:
        print("mask_2e (len, sum): ", len(mask_2e), np.sum(mask_2e))
        print("mask_pt (len, sum): ", len(mask_pt), np.sum(mask_pt))
        print("mask_Z (len, sum): ",  len(mask_Z),  np.sum(mask_Z))
        print("mask (len, sum): ",    len(mask),    np.sum(mask))


    # # # eta regions # # #

    ss = ss_all[mask]     # same-sign events

    abs_eta = np.column_stack([cols["abs_eta0"][mask], cols["abs_eta1"][mask]])   # (N, 2): exactly 2 electrons per selected event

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

    if outdir:
        os.makedirs(outdir, exist_ok=True)
        np.savez_compressed(os.path.join(outdir, f"{tag}_events.npz"),
                            mll=mll[mask], region=region, ss=ss,
                            abs_eta0=x_eta, abs_eta1=y_eta, eta_edges=np.array(eta_edges))


    # # # joint fit # # #

    region_pairs = {i: divmod(i, ny) for i in range(nx * ny)}

    fit = JointFit(
        mll=mll[mask],
        region=region,
        is_ss=ss,
        region_pairs=region_pairs,
        signal=signal,
    )


    stage1, stage1_status = None, None
    if two_stage:
        # stage 1: everything floats. It only has to put the shapes in the right place,
        # so strategy 1 is enough (use 2 if you want to be extra careful)
        m1 = new_minimizer(fit, verbose, strategy=1)
        stage1_status = m1.migrad()
        stage1 = {n: (v.getVal(), v.getError()) for n, v in fit.pars.items() if n.startswith("eps_")}
        print(f"[{tag}] stage 1 migrad status: {stage1_status} (shapes only; result not used directly)")
        del m1
        # stage 2: freeze the shapes, float only N_sig, N_bkg, eps
        freeze_shapes(fit)
    m = new_minimizer(fit, verbose, strategy=2)
    migrad_status = m.migrad()
    hesse_status = m.hesse()


    minos_status = None
    print(f"migrad status: {migrad_status}, hesse status: {hesse_status}")
    if migrad_status == 0:
        eps_set = ROOT.RooArgSet()
        for name, v in fit.pars.items():
            if name.startswith("eps_"):
                eps_set.add(v)
        minos_status = m.minos(eps_set)
        print("minos status:", minos_status)
    res = m.save(f"fitres_{tag}", f"fit result {tag}")   # after minos, so MINOS errors are stored
    res.Print()

    for name, v in fit.pars.items():
        if name.startswith("eps_"):
            line = f"{name} = {v.getVal():.3e} +{v.getAsymErrorHi():.2e} {v.getAsymErrorLo():.2e} (sym: {v.getError():.2e})"
            if stage1:
                line += f"   [stage 1: {stage1[name][0]:.3e} +- {stage1[name][1]:.2e}]"
            print(line)

    def at_limit(v):
        if v.isConstant():
            return False
        err = v.getError()
        rng = v.getMax() - v.getMin()
        tol = 1e-3 * (rng if rng < 1e29 else 1.0)
        if err > 0:
            tol = min(tol, 0.1 * err)
        near_min = abs(v.getVal() - v.getMin()) < tol
        near_max = v.getMax() < 1e29 and abs(v.getMax() - v.getVal()) < tol
        return near_min or near_max

    for n, v in fit.pars.items():
        if at_limit(v):
            print(f"at limit: {n} = {v.getVal():.4g} err={v.getError():.2g} range=({v.getMin():.3g}, {v.getMax():.3g})")

    elapsed = time.perf_counter() - start_time
    print(f"Elapsed time: {elapsed:.1f} s")

    if outdir:
        meta.update(
            tag=tag, signal=signal, files=list(files), n_files=len(files),
            eta_edges=list(eta_edges), region_pairs={str(k): list(v) for k, v in region_pairs.items()},
            mass_window=[lo, hi], fit_range=[FIT_LO, FIT_HI], gamma_z=GAMMA_Z, m_z=MZ,
            fft_nbins=FFT_NBINS if signal == "bwdcb" else None,
            fft_buffer=FFT_BUFFER if signal == "bwdcb" else None,
            sharing=SHARING, limits=LIMITS,
            n_events_total=int(len(mll)), n_2e=int(mask_2e.sum()), n_pt=int(mask_pt.sum()),
            n_Z=int(mask_Z.sum()), n_selected=int(mask.sum()), n_outside_eta_bins=int((region < 0).sum()),
            migrad_status=migrad_status, hesse_status=hesse_status, minos_status=minos_status,
            elapsed_s=elapsed, root_version=ROOT.gROOT.GetVersion(),
            date=datetime.datetime.now().isoformat(timespec="seconds"), argv=sys.argv,
            two_stage=two_stage, stage1_status=stage1_status, stage1_eps=stage1,)
        save_results(fit, m, res, tag, outdir, meta, make_plots)
    return fit, m


def condor_submit(jobs, args):
    """Write one wrapper + one submit file (one 'queue' per (year, run)) and submit it."""
    script  = os.path.abspath(__file__)
    workdir = os.path.dirname(script)
    logdir  = os.path.abspath(args.logdir)
    outdir  = os.path.abspath(args.outdir)      # must be reachable from the worker (EOS / shared fs)
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)

    # wrapper: environment + run the same script
    wrapper = os.path.join(logdir, "run_job.sh")
    with open(wrapper, "w") as f:
        f.write(f"#!/bin/bash\n{args.setup}\ncd {workdir}\nsource setup.sh \npython3 {script} \"$@\"\n")
    os.chmod(wrapper, 0o755)

    common = f"--outdir {outdir} --eta-edges {' '.join(str(e) for e in args.eta_edges)} --signal {args.signal}"
    if args.verbose:  common += " --verbose"
    if args.no_plots: common += " --no-plots"
    if args.two_stage: common += " --two-stage"

    lines = [
        f"executable     = {wrapper}",
        "universe       = vanilla",
        "should_transfer_files = NO",
        f"request_cpus   = 1",
        f"request_memory = {args.memory}",
        f'+JobFlavour    = "{args.flavour}"',
        "MY.SendCredential = True",          # CERN: needed to read/write EOS from the worker
        "",
    ]
    for year, sd in jobs:
        name = f"{year}_{sd}_{args.signal}" + ("_2stage" if args.two_stage else "")
        lines += [
            f"arguments = --year {year} --run {sd} {common}",
            f"output    = {logdir}/{name}.out",
            f"error     = {logdir}/{name}.err",
            f"log       = {logdir}/{name}.log",
            "queue",
            "",
        ]
    sub = os.path.join(logdir, "fit.sub")
    with open(sub, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {sub} ({len(jobs)} jobs)")
    if not args.dry_run:
        subprocess.run(["condor_submit", sub], check=True)


def merge_eps_csv(outdir, out_name="summary_eps.csv"):
    """Merge the per-fit <tag>_eps.csv files of `outdir` into one table `outdir/out_name`.
    - rows are sorted by (run, signal, param): the order must not depend on the file names, because
      string-sorting them puts "2022EE_..." before "2022_..." ("E" < "_" in ASCII) and breaks run order;
    - only files with exactly the current header (EPS_CSV_HEADER) are merged, older formats are skipped;
    - safe to re-run: the output itself is excluded from the inputs and is replaced atomically."""
    import glob, re
    paths = sorted(p for p in glob.glob(os.path.join(outdir, "*_eps.csv"))
                   if os.path.basename(p) != out_name)       # "summary_eps.csv" also matches *_eps.csv!
    if not paths:
        print(f"no *_eps.csv files found in {outdir}")
        return None
    rows, skipped = [], []
    for p in paths:
        with open(p, newline="") as fh:
            r = list(csv.reader(fh))
        if not r or r[0] != EPS_CSV_HEADER:                  # e.g. a file written by an older version of the code
            skipped.append((p, "different header"))
        elif len(r) < 2:
            skipped.append((p, "no data rows"))
        else:
            rows += r[1:]

    ri, si, pi = (EPS_CSV_HEADER.index(c) for c in ("run", "signal", "param"))
    natural = lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]   # eps_2 before eps_10
    rows.sort(key=lambda r: (r[ri], r[si], natural(r[pi])))
    
    out = os.path.join(outdir, out_name)
    tmp = out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EPS_CSV_HEADER)
        w.writerows(rows)
    os.replace(tmp, out)
    print(f"merged {len(paths) - len(skipped)} files, {len(rows)} rows -> {out}")
    for p, why in skipped:
        print(f"  skipped {p}: {why}")
    return out


# - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data-driven charge mis-identification rate calculation")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--eta-edges", type=float, nargs="+", default=[0., 1., 1.5, 2.], help="|eta| bin edges, in increasing order")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--merge", action="store_true",
                        help="merge the per-fit <tag>_eps.csv files in --outdir into summary_eps.csv and exit (run after the jobs finish)")
    parser.add_argument("--signal", choices=SIGNALS, default="voigt",
                        help="signal shape: voigt, dcb (double-sided Crystal Ball), bwdcb (Breit-Wigner x DCB, FFT convolution)")
    parser.add_argument("--year", default=None, help="only this year (e.g. 2024)")
    parser.add_argument("--run",  default=None, help="only this run/dataset tag (e.g. Run2024H-Prompt-v1)")
    parser.add_argument("--submit", action="store_true", help="submit one HTCondor job per (year, run)")
    parser.add_argument("--dry-run", action="store_true", help="with --submit: write the submit file only")
    parser.add_argument("--logdir", default="condor_logs")
    parser.add_argument("--flavour", default="tomorrow")
    parser.add_argument("--memory", default="8GB")
    parser.add_argument("--setup", default="source /cvmfs/sft.cern.ch/lcg/views/LCG_109a/x86_64-el9-gcc13-opt/setup.sh",
                        help="shell line(s) that set up ROOT on the worker (use what you use interactively)")
    parser.add_argument("--two-stage", action="store_true",
                        help="fit in two stages: all parameters float, then shapes are frozen and only N_sig, N_bkg, eps float")
    args = parser.parse_args()

    if args.outdir is None:
        args.outdir = "data_fit_results" if not args.two_stage else  "data_fit_result_2stage"

    if not args.verbose:
        ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
        ROOT.gErrorIgnoreLevel = ROOT.kError   # hides ROOT info and warnings, including TClass

    if len(args.eta_edges) < 2 or np.any(np.diff(args.eta_edges) <= 0):
        raise ValueError("--eta-edges needs at least two strictly increasing values")

    if args.merge:
        merge_eps_csv(args.outdir)
        sys.exit(0)



    # list of (year, run) to process
    jobs = [(year, sd) for year in data for _, sd in data[year]['DataRun']
            if (args.year is None or year == args.year) and (args.run is None or sd == args.run)]
    if not jobs:
        parser.error("no (year, run) matches --year/--run")

    if args.submit:
        condor_submit(jobs, args)
        sys.exit(0)

    # keep the default (voigt) tag unchanged so existing results are not renamed
    tag_suffix = ("" if args.signal == "voigt" else f"_{args.signal}") + ("_2stage" if args.two_stage else "")


    for year, sd in jobs:
        files_dataRun = []
        for pd in data[year]['DataSets']:
            files = nanoGetSampleFiles(
                os.path.join(treeBaseDir, data[year]['dataReco'], data[year]['dataSteps']),
                pd + '_' + sd
            )
            if len(list(files.keys())) != 1:
                raise ValueError(f"Expected one file list for {pd + '_' + sd}")
            fs = next(iter(files.values()))
            if not(all("EGamma" in s for s in fs)):
                raise ValueError(f"Unexpected file from DataSet != 'EGamma'. (coming from {list(files.keys())[0]}")
            files_dataRun += fs

        try:
            run_fit(files_dataRun, eta_edges=args.eta_edges, verbose=args.verbose,
                    tag=f"{year}_{sd}{tag_suffix}", outdir=args.outdir, make_plots=not args.no_plots,
                    signal=args.signal, two_stage=args.two_stage,
                    meta=dict(year=year, run=sd, data_reco=data[year]['dataReco'], data_steps=data[year]['dataSteps']))

        except ValueError as e:
            parser.error(str(e))