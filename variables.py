"""Variables the charge-flip rate can be binned in.

Shared by the analysis script (expr, default edges) and the plotting module (axis label),
so it lives in its own file to avoid a circular import.
"""

VARIABLES = {
    "eta": dict(expr="std::abs(Electron_eta[{i}])", label="|eta|", axis="|#eta|",
                default=[0., 1., 1.5, 2.]),
    "pt":  dict(expr="Electron_pt[{i}]", label="pT", axis="p_{T} [GeV]",
                default=[20., 30., 40., 50., 60., 70., 80., 90., 100., 200.]),   # 9 bins; electrons above the last edge are dropped
}