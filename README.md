`lib` and `setup.sh` are mutuated from [latinoRDF](https://github.com/latinos/plotsConfigurationsRDF/) and needs to be called before running the fits.

`rate_from_data.py` reads the DATA of all Run3 years and estimates the electron misidentification charge with Z-peak fits in different |η| regions.

`save_results.py` is a module for saving and plotting functions, used by `rate_from_data.py`.

`epsilon_in_years.py` plots the misidentification rates as a function of time, using the results of `rate_from_data.py`.
