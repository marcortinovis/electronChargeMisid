# Electron Charge Misidentification Rate

`lib` and `setup.sh`

Mutuated from [latinoRDF](https://github.com/latinos/plotsConfigurationsRDF/). `setup.sh` needs to be called before running the fits.
<br><br>

`year_samples.py`

Module to list all the DATA and MC samples considered.
<br><br>

`save_results.py`

Module for saving and plotting functions, used by `fit_core.py` and `rate_from_mc_flip.py`.
<br><br>

`validate_fit.py`

Module for the validation of fit results, checking for warnings, parameters at limit, errors.
<br><br>

___

`fit_core.py`

The fit script (Unbinned MLL). Divides the events in $\left(\left|\eta_i\right|, \left|\eta_j\right|\right)$ regions, separating $SS$ and $OS$ and performing a joint fit to estimate the charge misidentification rates $\epsilon_i$. Serves as the core of `rate_from_fit.py`.
<br><br>


`rate_from_fit.py`

Is based on `fit_core.py`. Fits the specified samples: `--samples DATA` or `--samples MONTECARLO`. Can be submitted as HTCondor jobs.
<br><br>


`fit_plotting.py`

Module for plotting fit results, called by `rate_from_fit.py` when results are merged and summarized (`--merge`).
<br><br>

___

`rate_from_mc_flip.py`

Computes the charge misidentification rate from MC using GEN level info. Uses either $\left|\eta\right|$ bins or $p_T$ bins.
<br><br>


`mc_plotting.py`

Module for plotting mc counting results, called by `rate_from_mc_flip.py`.
<br><br>


`variables.py`

Module declaring the variables for `rate_from_mc_flip.py` and `mc_plotting.py`.
<br><br>

___

`epsilon_in_years.py`

Plots the misidentification rates as a function of time, using the results from `rate_from_fit.py` and `rate_from_mc_flip.py`.
<br><br>


`pt_trend.py`

Module to save and plot the $p_T$ dependence inside the $|\eta|$ 2D bins from the fit results.
<br><br>
