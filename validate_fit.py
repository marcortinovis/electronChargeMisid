#!/usr/bin/env python3
"""
Sanity checks of the charge mis-ID fit results written by rate_from_data.py / save_results.py (<tag>.json).
Needs only numpy (no ROOT), so it runs anywhere; it can also be called right after a fit (see validate_file).

  python3 validate_fit.py data_fit/data_fit_results_2stage            # every fit result in a directory
  python3 validate_fit.py 'data_fit/*/2024_*.json' --quiet            # patterns (quoted or not), only the non-PASS ones
  python3 validate_fit.py results/ --strict --set chi2_max=4          # warnings -> exit code 1, change a threshold

Per fit: PASS (nothing to report), WARN (look at it), FAIL (do not use the numbers). Exit code 1 if any fit FAILs
(or WARNs, with --strict), 2 if no result was found. The thresholds in DEFAULTS are starting points, not validated cuts:
tune them with --set key=value.

Checks: migrad / hesse / minos status, covQual, EDM, invalid NLL; parameters at a limit, zero or NaN errors, eps that
did not move or look implausible, MINOS vs parabolic errors; covariance (empty, not positive definite, strong
correlations with an eps); yields (empty or sparse regions, fitted vs observed counts, chi2); events lost outside the
|eta| bins; in two-stage fits, stage 1 vs final eps.
"""
import argparse, csv, glob, json, math, os, re, sys
import numpy as np

DEFAULTS = dict(
    edm_max=1e-2,          # EDM above this -> warn (loose sanity bound, not Minuit's own convergence goal)
    eps_max=0.1,           # an eps above this looks wrong for electrons
    rel_err_warn=0.5,      # eps with error/value above this -> poorly constrained
    minos_asym_warn=0.5,   # |MINOS error / parabolic error - 1| above this -> non-parabolic
    corr_eps_warn=0.95,    # |rho| between an eps and any other floating parameter
    corr_any_warn=0.999,   # |rho| between any two parameters (near-degenerate)
    chi2_max=3.0,          # chi2/ndf (approximate) above this
    chi2_min_n=100,        # chi2 is not checked for histograms with fewer entries (typical for SS)
    min_os=1000,           # OS histograms with fewer entries -> warn
    min_ss=10,             # SS histograms with fewer entries -> warn
    yield_z=5.0,           # |fitted total - observed| / sqrt(observed) above this -> warn
    outside_frac=0.05,     # fraction of selected events outside the |eta| bins above this -> warn
    stage_diff_sigma=3.0,  # two-stage: |final eps - stage-1 eps| / stage-1 error above this -> warn
)
SEVERITY = {"error": 2, "warn": 1, "info": 0}
MIGRAD_HINT = {1: "covariance was made positive definite", 2: "Hesse invalid", 3: "EDM above maximum",
               4: "call limit reached", 5: "other failure"}       # usual Minuit2 meaning, check your ROOT version
ALWAYS_FLOATING = ("N_sig", "N_bkg")                              # + eps; the shapes are frozen in stage 2 of --two-stage

def _fin(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False

def _g(x, fmt=".4g"):
    return "None" if x is None else (format(x, fmt) if _fin(x) else str(x))

def _natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]

class Report:
    def __init__(self, tag, source=""):
        self.tag, self.source = tag, source
        self.findings, self.eps_lines, self.header = [], [], ""
    def add(self, sev, subject, msg):
        self.findings.append((sev, subject, msg))
    @property
    def n_error(self): return sum(f[0] == "error" for f in self.findings)
    @property
    def n_warn(self): return sum(f[0] == "warn" for f in self.findings)
    @property
    def status(self): return "FAIL" if self.n_error else ("WARN" if self.n_warn else "PASS")
    def first_problem(self):
        for sev in ("error", "warn"):
            for s, subj, msg in self.findings:
                if s == sev:
                    return f"{subj}: {msg}"
        return ""
    def text(self, show_eps=True, show_info=True):
        lines = [f"[{self.tag}] {self.status}   {self.header}"]
        for sev, subj, msg in sorted(self.findings, key=lambda f: -SEVERITY[f[0]]):
            if sev == "info" and not show_info:
                continue
            lines.append(f"    {sev.upper():5s} {subj}: {msg}")
        if show_eps:
            lines += [f"    {l}" for l in self.eps_lines]
        return "\n".join(lines)
    def to_dict(self, th=None):
        return dict(tag=self.tag, source=self.source, status=self.status, n_error=self.n_error, n_warn=self.n_warn,
                    findings=[dict(severity=s, subject=a, message=m) for s, a, m in self.findings], thresholds=th)

# ------------------------------------------------------------------ the checks
def check_status(res, rep, th):
    meta, fit = res.get("meta", {}), res.get("fit", {})
    mg = fit.get("migrad_status", meta.get("migrad_status"))
    he = fit.get("hesse_status", meta.get("hesse_status"))
    mi = fit.get("minos_status", meta.get("minos_status"))
    cq, edm, nll, ninv = fit.get("covQual"), fit.get("edm"), fit.get("minNll"), fit.get("numInvalidNLL")
    rep.header = (f"signal={fit.get('signal', meta.get('signal'))} two_stage={bool(meta.get('two_stage'))} "
                  f"tc={meta.get('tight_charge', 0)} | migrad={mg} hesse={he} minos={mi} covQual={cq} "
                  f"edm={_g(edm, '.1e')} minNll={_g(nll, '.7g')}")
    if mg is None:
        rep.add("error", "migrad", "status missing from the result")
    elif mg != 0:
        rep.add("error", "migrad", f"status {mg}" + (f" (typically: {MIGRAD_HINT[mg]})" if mg in MIGRAD_HINT else "")
                + ": the minimum is not reliable")
    if he is None:
        rep.add("error", "hesse", "status missing from the result")
    elif he != 0:
        rep.add("error", "hesse", f"status {he}: parabolic errors and covariance are unreliable")
    if mi is None:
        rep.add("info", "minos", "not run (MINOS only runs when migrad succeeds)")
    elif mi != 0:
        rep.add("warn", "minos", f"status {mi}: some MINOS errors may be missing")
    if cq == 3:
        pass
    elif cq == 2:
        rep.add("warn", "covQual", "2: full matrix but forced positive definite (errors approximate)")
    else:
        rep.add("error", "covQual", f"{cq}: covariance not accurate (3 = full and accurate)")
    if not _fin(edm):
        rep.add("error", "edm", f"not finite ({edm})")
    elif edm > th["edm_max"]:
        rep.add("warn", "edm", f"{edm:.2e} above {th['edm_max']:g}: minimiser may not have converged")
    if not _fin(nll):
        rep.add("error", "minNll", f"not finite ({nll})")
    if ninv:
        rep.add("warn", "numInvalidNLL", f"{ninv} invalid NLL evaluations (parameters tried outside the valid range)")
    if meta.get("two_stage") and meta.get("stage1_status") not in (0, None):
        rep.add("warn", "stage 1", f"migrad status {meta.get('stage1_status')}: the frozen shapes may be wrong")

def check_params(res, rep, th):
    meta, params = res.get("meta", {}), res.get("params", {})
    two_stage, minos_ran = bool(meta.get("two_stage")), meta.get("minos_status") is not None
    if not params:
        rep.add("error", "params", "no parameters in the result")
        return
    for name in sorted(params, key=_natural):
        p = params[name]
        base, is_eps = p.get("base", ""), name.startswith("eps_")
        val, err = p.get("value"), p.get("error")
        rng = f"[{'-inf' if p.get('min') is None else format(p['min'], 'g')}, {'inf' if p.get('max') is None else format(p['max'], 'g')}]"
        frozen = two_stage and not is_eps and base not in ALWAYS_FLOATING
        if not _fin(val):
            rep.add("error", name, f"value is not finite ({val})")
            continue
        if p.get("at_limit"):
            note = " (frozen from stage 1)" if frozen else ""
            rep.add("error" if is_eps else "warn", name, f"at limit: value {val:.4g} in {rng}{note}")
        if is_eps or base in ALWAYS_FLOATING:
            if not _fin(err) or err <= 0:
                rep.add("error" if is_eps else "warn", name, f"error is {err}: Hesse did not give a usable error")
        if not is_eps:
            continue
        if val > th["eps_max"]:
            rep.add("warn", name, f"value {val:.3g} is above {th['eps_max']:g}: implausible charge-flip rate")
        if val > 0 and _fin(err) and err / val > th["rel_err_warn"]:
            rep.add("warn", name, f"relative error {err / val:.0%} (value {val:.2e} +- {err:.1e}): poorly constrained")
        if p.get("start") is not None and val == p["start"]:
            rep.add("warn", name, "equal to its start value: the minimiser did not move it")
        if minos_ran:
            hi, lo = p.get("minos_hi"), p.get("minos_lo")
            if hi is None or lo is None:
                rep.add("warn", name, "no MINOS errors although MINOS ran")
            elif hi == 0 or lo == 0:
                rep.add("warn", name, f"MINOS error is zero on one side (+{hi:.2e} {lo:.2e}): limit reached?")
            elif _fin(err) and err > 0 and max(abs(abs(hi) / err - 1), abs(abs(lo) / err - 1)) > th["minos_asym_warn"]:
                rep.add("warn", name, f"MINOS +{hi:.2e} {lo:.2e} vs parabolic +-{err:.2e}: non-parabolic likelihood")

def check_covariance(res, rep, th):
    names = res.get("cov_names", [])
    cov, corr = np.array(res.get("cov", []), float), np.array(res.get("corr", []), float)
    n = len(names)
    if cov.ndim != 2 or cov.shape != (n, n) or n == 0 or corr.shape != (n, n):
        rep.add("error", "covariance", f"missing or inconsistent (cov {cov.shape}, corr {corr.shape}, {n} names)")
        return
    if not (np.isfinite(cov).all() and np.isfinite(corr).all()):
        rep.add("error", "covariance", "contains NaN or inf")
        return
    bad = [names[i] for i in np.flatnonzero(np.diag(cov) <= 0)]
    if bad:
        rep.add("error", "covariance", f"non-positive variance for {', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")
    ev = np.linalg.eigvalsh(0.5 * (corr + corr.T))                 # scale-free: use the correlation matrix
    if ev.min() < -1e-6:
        rep.add("error", "covariance", f"not positive definite (smallest eigenvalue of the correlation matrix {ev.min():.2e})")
    elif ev.min() < 1e-6:
        rep.add("warn", "covariance", f"nearly singular (smallest eigenvalue of the correlation matrix {ev.min():.2e})")
    off = np.abs(corr - np.diag(np.diag(corr)))
    for i, nm in enumerate(names):                                  # strongest partner of each eps
        if nm.startswith("eps_"):
            j = int(np.argmax(off[i]))
            if off[i, j] > th["corr_eps_warn"]:
                rep.add("warn", nm, f"|correlation| {off[i, j]:.3f} with {names[j]}")
    iu = np.argwhere(np.triu(off > th["corr_any_warn"], 1))
    if len(iu):
        pairs = ", ".join(f"{names[i]}/{names[j]}" for i, j in iu[:4])
        rep.add("warn", "covariance", f"{len(iu)} parameter pair(s) with |correlation| > {th['corr_any_warn']:g}: {pairs}")

def check_yields(res, rep, th):
    meta, yields = res.get("meta", {}), res.get("yields", {})
    pairs = meta.get("region_pairs", {})
    for key in sorted(yields, key=_natural):
        y, m = yields[key], re.fullmatch(r"(ss|os)_r(\d+)", key)
        sample = m.group(1) if m else "?"
        pr = pairs.get(m.group(2)) if m else None
        label = f"{key}" + (f" (bins {pr[0]},{pr[1]})" if pr else "")
        n, ns, nb = y.get("n_data"), y.get("n_sig_fit"), y.get("n_bkg_fit")
        if not (_fin(n) and _fin(ns) and _fin(nb)):
            rep.add("error", label, f"yields not finite (n_data={n}, n_sig={ns}, n_bkg={nb})")
            continue
        if ns < -1e-6 or nb < -1e-6:
            rep.add("error", label, f"negative fitted yield (n_sig={ns:.3g}, n_bkg={nb:.3g})")
        if n == 0:
            rep.add("warn", label, "empty histogram: its parameters are unconstrained")
        elif n < (th["min_ss"] if sample == "ss" else th["min_os"]):
            rep.add("warn", label, f"only {int(n)} events: shape parameters poorly constrained")
        z = (ns + nb - n) / math.sqrt(max(n, 1))
        if abs(z) > th["yield_z"]:
            rep.add("warn", label, f"fitted total {ns + nb:.1f} vs {int(n)} observed ({z:+.1f} sigma): extended fit not closing")
        chi2 = y.get("chi2_per_ndf_approx")
        if chi2 is not None and n >= th["chi2_min_n"]:
            if not _fin(chi2) or chi2 > th["chi2_max"]:
                rep.add("warn", label, f"chi2/ndf (approx.) = {_g(chi2, '.2f')} above {th['chi2_max']:g}")

def check_meta(res, rep, th):
    meta, params = res.get("meta", {}), res.get("params", {})
    sel, out = meta.get("n_selected"), meta.get("n_outside_eta_bins")
    if sel == 0:
        rep.add("error", "selection", "no event selected")
    elif sel and out is not None and out / sel > th["outside_frac"]:
        rep.add("warn", "selection", f"{out / sel:.1%} of the {sel} selected events are outside the |eta| bins "
                f"(edges {meta.get('eta_edges')}) and are not used")
    st1 = meta.get("stage1_eps")
    if meta.get("two_stage") and st1:
        for name, (v1, e1) in sorted(st1.items(), key=lambda kv: _natural(kv[0])):
            v2 = params.get(name, {}).get("value")
            if _fin(v1) and _fin(e1) and e1 > 0 and _fin(v2) and abs(v2 - v1) / e1 > th["stage_diff_sigma"]:
                rep.add("warn", name, f"stage 2 value {v2:.3e} differs from stage 1 ({v1:.3e} +- {e1:.1e}) by {abs(v2 - v1) / e1:.1f} sigma")

def eps_summary(res):
    out = []
    for name in sorted((n for n in res.get("params", {}) if n.startswith("eps_")), key=_natural):
        p = res["params"][name]
        s = f"{name} = {_g(p.get('value'), '.3e')} +- {_g(p.get('error'), '.1e')}"
        if p.get("minos_hi") is not None and p.get("minos_lo") is not None:
            s += f"   MINOS +{p['minos_hi']:.1e} {p['minos_lo']:.1e}"
        if p.get("eta_lo") is not None:
            s += f"   |eta| in [{p['eta_lo']:g}, {p['eta_hi']:g})"
        out.append(s)
    return out

# ------------------------------------------------------------------ entry points
def is_fit_result(d):
    return isinstance(d, dict) and all(k in d for k in ("meta", "fit", "params"))

def validate_dict(res, tag=None, th=None, source=""):
    th = {**DEFAULTS, **(th or {})}
    rep = Report(tag or res.get("meta", {}).get("tag") or "?", source)
    for check in (check_status, check_params, check_covariance, check_yields, check_meta):
        try:
            check(res, rep, th)
        except Exception as e:                  # a bug in one check must not hide the others
            rep.add("warn", "validator", f"{check.__name__} crashed: {e!r}")
    rep.eps_lines = eps_summary(res)
    return rep

def validate_file(path, th=None, write=True, quiet=False, show_eps=True):
    """Validate one <tag>.json. Prints the report (nothing for a PASS if quiet), writes <tag>_validation.json
    next to it, returns the Report. This is what rate_from_data.py calls right after a fit."""
    with open(path) as fh:
        res = json.load(fh)
    if not is_fit_result(res):
        raise ValueError(f"{path} is not a fit result (needs meta / fit / params)")
    rep = validate_dict(res, th=th, source=path)
    if not (quiet and rep.status == "PASS"):
        print(rep.text(show_eps=show_eps))
    if write:
        with open(os.path.splitext(path)[0] + "_validation.json", "w") as fh:
            json.dump(rep.to_dict({**DEFAULTS, **(th or {})}), fh, indent=1)
    return rep

def collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            hits = sorted(glob.glob(os.path.join(p, "*.json")))
        elif any(c in p for c in "*?["):
            hits = sorted(glob.glob(p))
        elif os.path.isfile(p):
            hits = [p]
        else:
            sys.exit(f"no such file or directory: {p}")
        out += [h for h in hits if not h.endswith(("_validation.json", "_flip.json"))]
    return list(dict.fromkeys(out))

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="result .json files, directories containing them, or patterns")
    ap.add_argument("--strict", action="store_true", help="warnings also give exit code 1")
    ap.add_argument("--quiet", action="store_true", help="print only the fits that are not PASS")
    ap.add_argument("--no-write", action="store_true", help="do not write <tag>_validation.json or the summary csv")
    ap.add_argument("--summary", default=None,
                    help="summary csv (default: <dir>/validation_summary.csv when a directory was given)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change a threshold, e.g. --set chi2_max=4 (keys: " + ", ".join(DEFAULTS) + ")")
    a = ap.parse_args(argv)

    th = {}
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in DEFAULTS or not v:
            ap.error(f"--set {kv!r}: key must be one of {', '.join(DEFAULTS)} and have a value")
        th[k] = float(v)

    reports, skipped = [], 0
    for path in collect(a.paths):
        try:
            with open(path) as fh:
                res = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"skipped {path}: {e}")
            skipped += 1
            continue
        if not is_fit_result(res):
            skipped += 1                                     # e.g. an MC *_flip.json or a stray json
            continue
        rep = validate_dict(res, th=th, source=path)
        meta = res["meta"]
        rep.sortkey = (_natural(meta.get("year", "")), _natural(meta.get("run", "")), _natural(rep.tag))
        rep.meta = meta
        rep.fit = res["fit"]
        reports.append(rep)
        if not a.no_write:
            with open(os.path.splitext(path)[0] + "_validation.json", "w") as fh:
                json.dump(rep.to_dict({**DEFAULTS, **th}), fh, indent=1)
    if not reports:
        print("no fit result found" + (f" ({skipped} other json files skipped)" if skipped else ""))
        return 2
    reports.sort(key=lambda r: r.sortkey)

    for r in reports:
        if not (a.quiet and r.status == "PASS"):
            print(r.text(show_eps=not a.quiet))
    print(f"\n{'tag':46s} {'status':6s} {'err':>3s} {'warn':>4s} {'migrad':>6s} {'hesse':>5s} {'covQ':>4s}  first problem")
    for r in reports:
        f = r.fit
        print(f"{r.tag[:46]:46s} {r.status:6s} {r.n_error:3d} {r.n_warn:4d} {str(f.get('migrad_status')):>6s} "
              f"{str(f.get('hesse_status')):>5s} {str(f.get('covQual')):>4s}  {r.first_problem()[:70]}")
    n = {s: sum(r.status == s for r in reports) for s in ("PASS", "WARN", "FAIL")}
    print(f"\n{len(reports)} fits: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL"
          + (f"  ({skipped} other json files skipped)" if skipped else ""))

    summary = a.summary or next((os.path.join(p, "validation_summary.csv") for p in a.paths if os.path.isdir(p)), None)
    if summary and not a.no_write:
        tmp = summary + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tag", "year", "run", "status", "n_error", "n_warn", "migrad", "hesse", "minos", "covQual", "edm", "first_problem"])
            for r in reports:
                f, m = r.fit, r.meta
                w.writerow([r.tag, m.get("year"), m.get("run"), r.status, r.n_error, r.n_warn, f.get("migrad_status"),
                            f.get("hesse_status"), f.get("minos_status"), f.get("covQual"), f.get("edm"), r.first_problem()])
        os.replace(tmp, summary)
        print(f"summary written to {summary}")
    return 1 if (n["FAIL"] or (a.strict and n["WARN"])) else 0

if __name__ == "__main__":
    sys.exit(main())