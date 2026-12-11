import os
import json
import csv
import numpy as np
import ROOT
# columns of the per-fit <tag>_eps.csv; the merge step in the fit script imports this same list
EPS_CSV_HEADER = ["tag", "year", "run", "signal", "param", "eta_lo", "eta_hi", "value",
                  "err_sym", "minos_hi", "minos_lo", "migrad", "hesse", "minos", "covQual", "edm", "minNll"]
# columns of the per-year MC <tag>_flip.csv (one row per |eta| bin)
MC_CSV_HEADER = ["tag", "year", "variable", "tight_charge", "var_lo", "var_hi", "n_flip", "n_total",
                 "rate",] #"err_sym"]#, "ci_lo", "ci_hi"]
# columns of the per-year MC <tag>_eps_mc.csv (one row per |eta| bin); param/eta_lo/eta_hi/value/err_sym
# use the same names as EPS_CSV_HEADER so the MC truth can be joined with the fit results.
# The file name deliberately does NOT end in _eps.csv, so a glob for the fit CSVs never picks it up.
MC_EPS_CSV_HEADER = ["tag", "year", "variable", "tight_charge", "param", "var_lo", "var_hi", "value", "err_sym"]


def _mat_to_np(mat):
    n = mat.GetNrows()
    return np.array([[mat(i, j) for j in range(n)] for i in range(n)])

def _fin(x):
    return float(x) if np.isfinite(x) else None

def _at_limit(val, vmin, vmax, err):
    """True if val sits on a parameter limit.
    The tolerance is 1e-3 of the range, but never more than 0.1 sigma: a fixed fraction of the range
    (e.g. 5e-4 for eps in (0, 0.5)) is larger than eps itself in the barrel and gave false positives."""
    rng = vmax - vmin
    tol = 1e-3 * (rng if np.isfinite(rng) else 1.0)
    if np.isfinite(err) and err > 0:
        tol = min(tol, 0.1 * err)
    return bool(abs(val - vmin) < tol or abs(val - vmax) < tol)

def save_results(fit, m, res, tag, outdir, meta, make_plots=True):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, tag)
    edges = meta["eta_edges"]
    sharing = meta["sharing"]

    # ---- parameters
    params = {}
    for name, v in fit.pars.items():
        b, sample, reg = fit.info[name]
        vmin, vmax = v.getMin(), v.getMax()
        d = dict(base=b, sample=sample, region=reg,
                 value=v.getVal(), error=v.getError(), start=fit.start[name],
                 min=_fin(vmin), max=_fin(vmax),
                 at_limit=_at_limit(v.getVal(), vmin, vmax, v.getError()),
                 minos_hi=v.getAsymErrorHi() if v.hasAsymError() else None,
                 minos_lo=v.getAsymErrorLo() if v.hasAsymError() else None)
        if name.startswith("eps_"):
            k = int(name.split("_")[1])
            d["base"] = "eps"            # was eps / eps_a / eps_b depending on which region wrote last
            d["sample"] = None
            d["region"] = None
            d["used_in_regions"] = [i for i, (a, b_) in fit.region_pairs.items() if k in (a, b_)]
            d["eta_lo"], d["eta_hi"] = edges[k], edges[k + 1]
        else:
            # fit.info keeps the LAST (sample, region) that wrote a shared parameter -> blank what is shared
            if sharing[b] in ("region", "global"):
                d["sample"] = None
            if sharing[b] in ("sample", "global"):
                d["region"] = None
        params[name] = d

    # ---- fit quality / status
    fitinfo = dict(
        signal=meta.get("signal"),
        status_last_step=res.status(),            # MINOS if it ran, otherwise HESSE
        covQual=res.covQual(), edm=res.edm(),
        minNll=res.minNll(), numInvalidNLL=res.numInvalidNLL(),
        migrad_status=meta.get("migrad_status"),
        hesse_status=meta.get("hesse_status"),
        minos_status=meta.get("minos_status"),    # None = MINOS skipped
        status_history=[(str(res.statusLabelHistory(k)), res.statusCodeHistory(k))
                        for k in range(res.numStatusHistory())],
    )
    fitinfo["converged"] = (fitinfo["migrad_status"] == 0
                            and fitinfo["hesse_status"] == 0
                            and fitinfo["covQual"] == 3)

    # ---- covariance / correlation (order = floatParsFinal)
    cov_names = [p.GetName() for p in res.floatParsFinal()]
    cov = _mat_to_np(res.covarianceMatrix())
    corr = _mat_to_np(res.correlationMatrix())

    # ---- yields per (sample, region)
    yields = {}
    for (sample, i), data in fit.datasets.items():
        sig_pdf, expo, n_sig = fit.comps[sample, i]
        n_bkg = fit.pdfs[sample, i].coefList().at(1)      # RooAddPdf coefficients = (n_sig, N_bkg), independent of sharing
        yields[f"{sample}_r{i}"] = dict(
            n_data=data.numEntries(),
            n_sig_fit=n_sig.getVal(),
            n_bkg_fit=n_bkg.getVal())

    # ---- derived: SS fraction of each region with propagated error
    derived = {}
    for i, (a, b_) in fit.region_pairs.items():
        f = ROOT.RooFormulaVar(f"f_ss_r{i}", "@0+@1-2*@0*@1",
                               ROOT.RooArgList(fit.pars[f"eps_{a}"], fit.pars[f"eps_{b_}"]))
        try:
            err = f.getPropagatedError(res)
        except Exception:
            err = None
        derived[f"f_ss_r{i}"] = dict(value=f.getVal(), error=err)

    # ---- ROOT file: result + workspace + plots
    fout = ROOT.TFile.Open(base + ".root", "RECREATE")
    res.Write()

    ws = ROOT.RooWorkspace(f"ws_{tag}")
    wimport = getattr(ws, "import")
    for d in fit.datasets.values():
        wimport(d)
    for p in fit.pdfs.values():
        wimport(p)
    ws.saveSnapshot("postfit", ws.allVars())
    ws.Write()

    if make_plots:
        plo, phi = meta["mass_window"]
        flo, fhi = meta["fit_range"]
        fit.x.setRange("fit", flo, fhi)     # named range, used to normalise the curves
        fit.x.setRange(plo, phi)            # widen the observable, after the fit and workspace are saved
        norm = ROOT.RooFit.NormRange("fit")
        keep = []
        for (sample, i), pdf in fit.pdfs.items():
            #data = fit.datasets[sample, i]
            data = ROOT.RooDataSet.from_numpy(
                {"mll": np.asarray(fit.data_wide[sample, i], dtype=np.float64)}, [fit.x],
                name=f"dataw_{sample}_r{i}")
            if data.numEntries() == 0:
                continue
            t = f"{sample}_r{i}"
            sig_name = fit.comps[sample, i][0].GetName()      # voigt_*, dcb_* or bwdcb_*
            expo_name = fit.comps[sample, i][1].GetName()
            frame = fit.x.frame(ROOT.RooFit.Bins(60), ROOT.RooFit.Title(f"{tag} {t}"))
            data.plotOn(frame, ROOT.RooFit.Name("data"))
            pdf.plotOn(frame, ROOT.RooFit.Name("total"), norm)
            pdf.plotOn(frame, ROOT.RooFit.Name("total_fit"), ROOT.RooFit.Range("fit"), norm,
                       ROOT.RooFit.Invisible())
            pdf.plotOn(frame, ROOT.RooFit.Components(sig_name), ROOT.RooFit.LineStyle(ROOT.kDashed),
                       ROOT.RooFit.LineColor(ROOT.kRed), norm)
            pdf.plotOn(frame, ROOT.RooFit.Components(expo_name), ROOT.RooFit.LineStyle(ROOT.kDashed),
                       ROOT.RooFit.LineColor(ROOT.kGreen + 2), norm)
            yields[t]["chi2_per_ndf_approx"] = frame.chiSquare("total_fit", "data")
            pframe = fit.x.frame(ROOT.RooFit.Title(""))
            pframe.addPlotable(frame.pullHist("data", "total_fit"), "P")

            c = ROOT.TCanvas(f"c_{t}", f"{tag} {t}", 800, 800)
            p1 = ROOT.TPad("p1", "", 0, 0.3, 1, 1); p2 = ROOT.TPad("p2", "", 0, 0, 1, 0.3)
            p1.Draw(); p2.Draw()
            p1.cd(); frame.Draw()
            p2.cd(); pframe.Draw()
            c.SaveAs(f"{base}_{t}.png")
            c.Write()
            keep += [frame, pframe, c, p1, p2, data]
        fit.x.setRange(flo, fhi)            # restore: `fit` is returned to the caller and must keep the fit range
    fout.Close()

    # ---- JSON
    out = dict(meta=meta, fit=fitinfo, params=params, derived=derived, yields=yields,
               cov_names=cov_names, cov=cov.tolist(), corr=corr.tolist())
    with open(base + ".json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    # ---- one CSV per fit (parallel condor jobs must not append to one shared file);
    #      merge afterwards with:  python3 <fit script> --merge --outdir <outdir>
    path = base + "_eps.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EPS_CSV_HEADER)
        for name, d in params.items():
            if name.startswith("eps_"):
                w.writerow([tag, meta.get("year"), meta.get("run"), meta.get("signal"), name,
                            d["eta_lo"], d["eta_hi"], d["value"], d["error"], d["minos_hi"], d["minos_lo"],
                            meta.get("migrad_status"), meta.get("hesse_status"), meta.get("minos_status"),
                            fitinfo["covQual"], fitinfo["edm"], fitinfo["minNll"]])




# ------------



# def _clopper_pearson(n_pass, n_total, level=0.682689):
#     """central Clopper-Pearson interval (default 68.3% = 1 sigma); (None, None) if n_total == 0.
#     Unlike the symmetric binomial error, it stays meaningful when n_pass is 0 or very small
#     (typical for the MC flip rate in the barrel)."""
#     if n_total <= 0:
#         return None, None
#     lo = ROOT.TEfficiency.ClopperPearson(n_total, n_pass, level, False)
#     hi = ROOT.TEfficiency.ClopperPearson(n_total, n_pass, level, True)
#     return lo, hi


def save_mc_results(tag, outdir, meta, bins, n_double, n_events, eps=None):
    """Save the MC charge-flip rates of one year to <outdir>/<tag>_flip.{csv,json}
    and, if `eps` is given, the eps values to <outdir>/<tag>_eps_mc.csv (and the "eps" key of the json).
    `bins` is a list of objects with .lo .hi .n_flip .n_total .tc_counts (BinResult in the MC script).
    `eps` is an object with .eps .err (nb,) and .n_pair .n_ss .P (nb, nb) (EpsResult in the MC script)."""
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, tag)

    rows = []
    for b in bins:
        n, k = b.n_total, b.n_flip
        rate = k / n if n > 0 else None
        #err = float(np.sqrt(rate * (1 - rate) / n)) if n > 0 else None   # 0 if k == 0: use the CI then
        #ci_lo, ci_hi = _clopper_pearson(k, n)
        rows.append(dict(var_lo=b.lo, var_hi=b.hi, n_flip=k, n_total=n, rate=rate,
                         flips_by_tight_charge={str(v): c for v, c in b.tc_counts.items()}))

    double_flip = dict(n_double=n_double, n_events=n_events,
                       fraction=(n_double / n_events if n_events else None))

    eps_rows, pair_grid = [], None
    if eps is not None:
        edges = meta["edges"]
        eps_rows = [dict(param=f"eps_{k}", var_lo=edges[k], var_hi=edges[k + 1],
                 value=_fin(eps.eps[k]), err_sym=_fin(eps.err[k]))
            for k in range(len(eps.eps))]
        # grid indices are [|eta| bin of electron 0, |eta| bin of electron 1]
        pair_grid = dict(n_pair=eps.n_pair.tolist(), n_ss=eps.n_ss.tolist(),
                         ss_fraction=[[_fin(x) for x in row] for row in eps.P])

    with open(base + "_flip.json", "w") as fh:
        json.dump(dict(meta=meta, bins=rows, double_flip=double_flip, eps=eps_rows, pair_grid=pair_grid),
                  fh, indent=1, default=float)

    path = base + "_flip.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(MC_CSV_HEADER)
        for r in rows:
            w.writerow([tag, meta.get("year"), meta.get("variable"), meta.get("tight_charge"),
                        r["var_lo"], r["var_hi"], r["n_flip"], r["n_total"], r["rate"]])
    print(f"saved {path}")

    if eps is not None:
        path_eps = base + "_eps_mc.csv"
        with open(path_eps, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(MC_EPS_CSV_HEADER)
            for r in eps_rows:
                w.writerow([tag, meta.get("year"), meta.get("variable"), meta.get("tight_charge"),
                            r["param"], r["var_lo"], r["var_hi"], r["value"], r["err_sym"]])
        print(f"saved {path_eps}")
    return path

def merge_eps_csv(outdir, out_name="summary_eps_mc.csv"):
    """Merge the per-year <tag>_eps_mc.csv files of `outdir` into one table `outdir/out_name`.
    - rows are sorted by (year, variable, tight_charge, var_lo), independent of the file names;
    - only files with exactly the current header (MC_EPS_CSV_HEADER) are merged;
    - safe to re-run: the output itself is excluded from the inputs (it also matches *_eps_mc.csv!)
    and is replaced atomically."""
    import glob, re
    paths = sorted(p for p in glob.glob(os.path.join(outdir, "*_eps_mc.csv"))
               if os.path.basename(p) != out_name)
    if not paths:
        print(f"no *_eps_mc.csv files found in {outdir}")
        return None
    rows, skipped = [], []
    for p in paths:
        with open(p, newline="") as fh:
            r = list(csv.reader(fh))
        if not r or r[0] != MC_EPS_CSV_HEADER:
            skipped.append((p, "different header"))
        elif len(r) < 2:
            skipped.append((p, "no data rows"))
        else:
            rows += r[1:]

    yi, vi, ti, ei = (MC_EPS_CSV_HEADER.index(c) for c in ("year", "variable", "tight_charge", "var_lo"))
    natural = lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]   # "2022" before "2022EE"
    rows.sort(key=lambda r: (natural(r[yi]), r[vi], int(r[ti]), float(r[ei])))

    out = os.path.join(outdir, out_name)
    tmp = out + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(MC_EPS_CSV_HEADER)
        w.writerows(rows)
    os.replace(tmp, out)
    print(f"merged {len(paths) - len(skipped)} files, {len(rows)} rows -> {out}")
    for p, why in skipped:
        print(f"  skipped {p}: {why}")
    return out