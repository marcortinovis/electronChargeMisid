import numpy as np
import os
import ROOT
import argparse
from search_files import SearchFiles
import sys
import subprocess

from fit_core import run_fit, merge_eps_csv, SIGNALS
from fit_plotting import plot_fit_summary

searchFiles = SearchFiles()
redirector = 'root://eoscms.cern.ch/'

def nanoGetSampleFiles(path, name):
  _files = searchFiles.searchFiles(path, name, redirector=redirector)
  if len(_files)==0:
    print('zero files found!', path, name)
  return  {name : _files}

import year_samples # available: DATA, MONTECARLO

treeBaseDir = '/eos/cms/store/group/phys_higgs/cmshww/amassiro/HWWNano'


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

    common = f"--samples {args.samples} --outdir {outdir} --eta-edges {' '.join(str(e) for e in args.eta_edges)} --signal {args.signal}"
    if args.verbose:  common += " --verbose"
    if args.no_plots: common += " --no-plots"
    if args.two_stage: common += " --two-stage"
    if args.tight_charge: common += f" --tight-charge {args.tight_charge}"
    if args.dump_only: common += " --dump-only"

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
        name = f"{year}_{sd}_{args.samples}_{args.signal}" + ("_2stage" if args.two_stage else "") \
               + (f"_tc{args.tight_charge}" if args.tight_charge else "")
        lines += [
            f"arguments = --year {year} --run {sd} {common}",
            f"output    = {logdir}/{name}.out",
            f"error     = {logdir}/{name}.err",
            f"log       = {logdir}/{name}.log",
            "queue",
            "",
        ]
    sub = os.path.join(logdir, f"fit_{args.samples}.sub")
    with open(sub, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {sub} ({len(jobs)} jobs)")
    if not args.dry_run:
        subprocess.run(["condor_submit", sub], check=True)


# - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # - # 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data-driven charge mis-identification rate calculation")
    parser.add_argument("--samples", required=True, choices=["DATA", "MONTECARLO"],
                        help="name of the sample dictionary in year_samples.py (available: DATA, MONTECARLO)")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--eta-edges", type=float, nargs="+", default=[0., 1., 1.5, 2.], help="|eta| bin edges, in increasing order")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--merge", action="store_true",
                        help="merge the per-fit <tag>_eps.csv files in --outdir into summary_eps.csv, plot it (unless --no-plots) and exit (run after the jobs finish)")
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
    parser.add_argument("--tight-charge", nargs="?", const=2, default=0, type=int, choices=[0, 1, 2],
                        metavar="{0,1,2}",
                        help="require Electron_tightCharge >= N for both electrons. "
                             "Not passed: 0 (no cut). Passed without value: 2. Passed with a value: that value")
    parser.add_argument("--dump-only", action="store_true",
                        help="only write the <tag>_events.npz files ... and skip the fit")
    args = parser.parse_args()

    SAMP = getattr(year_samples, args.samples, None)
    if not isinstance(SAMP, dict):
        parser.error(f"year_samples has no dictionary named {args.samples!r}")


    if not args.verbose:
        ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
        ROOT.gErrorIgnoreLevel = ROOT.kError   # hides ROOT info and warnings, including TClass

    tag_suffix = (f"_{args.samples}") \
                + (f"_{args.signal}") \
                + ("_2stage" if args.two_stage else "") \
                + (f"_tc{args.tight_charge}" if args.tight_charge else "")
    
    if len(args.eta_edges) < 2 or np.any(np.diff(args.eta_edges) <= 0):
        parser.error("--eta-edges needs at least two strictly increasing values")



    if args.samples == 'DATA':

        if args.outdir is None:
            args.outdir = "./data_fit/" \
                        + ("data_fit_results" if not args.two_stage else "data_fit_results_2stage") \
                        + (f"_tc{args.tight_charge}" if args.tight_charge else "")

        if args.merge:
            out = merge_eps_csv(args.outdir)
            if out and not args.no_plots:
                plot_fit_summary(out)
            sys.exit(0)

        # list of (year, run) to process
        jobs = [(year, sd) for year in SAMP for _, sd in SAMP[year]['DataRun']
                if (args.year is None or year == args.year) and (args.run is None or sd == args.run)]
        if not jobs:
            parser.error("no (year, run) matches --year/--run")

        if args.submit:
            condor_submit(jobs, args)
            sys.exit(0)

        for year, sd in jobs:
            files_dataRun = []
            for pd in SAMP[year]['DataSets']:
                files = nanoGetSampleFiles(
                    os.path.join(treeBaseDir, SAMP[year]['dataReco'], SAMP[year]['dataSteps']),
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
                        signal=args.signal, two_stage=args.two_stage, tight_charge=args.tight_charge,
                        dump_only=args.dump_only,
                        meta=dict(samples=args.samples, year=year, run=sd, data_reco=SAMP[year]['dataReco'], data_steps=SAMP[year]['dataSteps']))

            except ValueError as e:
                parser.error(str(e))

    elif args.samples == 'MONTECARLO':

        if args.run not in (None, "MC"):
            parser.error("--run is not used with --samples MONTECARLO")

        if args.outdir is None:
            args.outdir = "./mc_fit/" \
                        + ("mc_fit_results" if not args.two_stage else "mc_fit_results_2stage") \
                        + (f"_tc{args.tight_charge}" if args.tight_charge else "")

        if args.merge:
            out = merge_eps_csv(args.outdir)
            if out and not args.no_plots:
                plot_fit_summary(out)
            sys.exit(0)

        if args.year is not None and args.year not in SAMP:
            parser.error(f"year {args.year!r} not in {args.samples}")
        years = list(SAMP.keys()) if args.year is None else [args.year]
        jobs = [(year, "MC") for year in years]

        if args.submit:
            condor_submit(jobs, args)
            sys.exit(0)

        for year, _ in jobs:
            mc = SAMP[year]
            names = [mc["files"]] if isinstance(mc["files"], str) else list(mc["files"])
            path = os.path.join(treeBaseDir, mc["mcProduction"], mc["mcSteps"])
            files_mc = []
            for name in names:
                found = nanoGetSampleFiles(path, name)[name]     # list of files, not the dict
                files_mc += [str(f) for f in found]
            if not files_mc:
                parser.error(f"no MC files found for {year} in {path} (samples: {names})")

            try:
                run_fit(files_mc, eta_edges=args.eta_edges, verbose=args.verbose,
                        tag=f"{year}_{tag_suffix}", outdir=args.outdir, make_plots=not args.no_plots,
                        signal=args.signal, two_stage=args.two_stage, tight_charge=args.tight_charge,
                        dump_only=args.dump_only,
                        meta=dict(samples=args.samples, year=year,
                                    mc_production=mc["mcProduction"], mc_steps=mc["mcSteps"], mc_files=mc["files"]))
            except ValueError as e:
                parser.error(str(e))


    else:
        parser.error(f"no processing defined for --samples {args.samples}")