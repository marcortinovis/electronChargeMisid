import numpy
import pandas as pd
from matplotlib import pyplot as plt
plt.rcParams['axes.prop_cycle'] = plt.cycler(
    color=['indianred', 'cornflowerblue', 'darkseagreen']
)

IN_CSV = './data_fit_results/summary_eps.csv'

df = pd.read_csv(IN_CSV)

epss = df['param'].unique()

eps_mask = { 
    eps: df['param'] == eps for eps in epss
}
eps_value = {
    k: df['value'][mask] for k, mask in eps_mask.items()
}
eps_err_sym = {
    k: df['err_sym'][mask] for k, mask in eps_mask.items()
}
eps_run = {
    k: df['run'][mask] for k, mask in eps_mask.items()
}

fig, ax = plt.subplots(figsize=(20, 4))
for eps in epss:
    ax.errorbar(range(len(eps_value[eps])), eps_value[eps], eps_err_sym[eps], capsize=3, label=eps)
ax.set_xticks(range(len(eps_run[epss[0]])))
ax.set_xticklabels(eps_run[epss[0]], rotation=45, ha='right')
ax.set_ylim(0., 0.016)
ax.grid()
ax.legend()
fig.savefig('test.png', bbox_inches='tight')
