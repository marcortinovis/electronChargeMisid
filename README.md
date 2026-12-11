# Electron Charge Misidentification Rate
## an attempt in estimiation

`lib` and `setup.sh`

Mutuated from [latinoRDF](https://github.com/latinos/plotsConfigurationsRDF/). `setup.sh` needs to be called before running the fits.
<br><br>


`fit_core.py`

The fit script (Unbinned MLL). Divides the events in $\left(\left|\eta_i\right|, \left|\eta_j\right|\right)$ regions, separating $SS$ and $OS$ and performing a joint fit to estimate the charge misidentification rates $\epsilon_i$. Serves as the core of `rate_from_fit.py`.
<br><br>


`rate_from_fit.py`

Is based on `fit_core.py`. Fits the specified samples: `--samples DATA` or `--samples MONTECARLO`. Can be submitted as HTCondor jobs.
<br><br>


`rate_from_mc_flip.py`

Computes the charge misidentification rate from MC using GEN level info. Uses either $\left|\eta\right|$ bins or $p_T$ bins. Can be submitted as HTCondor jobs.
<br><br>


`save_results.py`

Module for saving and plotting functions, used by `fit_core.py` and `rate_from_mc_flip.py`.
<br><br>


`epsilon_in_years.py`

Plots the misidentification rates as a function of time, using the results from `rate_from_fit.py` and `rate_from_mc_flip.py`.
<br><br>
