import sys
import pandas as pd
import argparse
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description="Plot data-driven electron charge misidentification rates along the eras")
parser.add_argument("--resdir", default='data_fit_results', help="results directory to plot (default: data_fit_results)")
args = parser.parse_args()

IN_CSV = f'./{args.resdir}/summary_eps.csv'
SIGNALS = ['voigt', 'dcb', 'bwdcb']
COLORS = dict(zip(SIGNALS, ['indianred', 'cornflowerblue', 'darkseagreen']))   # color = signal
MARKERS = ['o', 's', '^', 'v', 'D', 'P']                                       # marker = parameter
MS = 3                                                                         # small markers

df = pd.read_csv(IN_CSV)

signals = [s for s in SIGNALS if s in df['signal'].unique()]
if not signals:
    sys.exit(f"none of {SIGNALS} found; available: {sorted(df['signal'].unique())}")
df = df[df['signal'].isin(signals)]

params = sorted(df['param'].unique())
pmarker = {p: MARKERS[k % len(MARKERS)] for k, p in enumerate(params)}

runs = sorted(df['run'].unique())              # alphabetical = chronological for RunYYYYX-... names
xpos = {r: k for k, r in enumerate(runs)}


def draw(ax, sigs, dodge=0.0):
    """Draw all (signal, param) series; x is shifted slightly per signal to avoid overlap."""
    for i, s in enumerate(sigs):
        off = (i - (len(sigs) - 1) / 2) * dodge
        for p in params:
            d = df[(df['signal'] == s) & (df['param'] == p)]
            if d.empty:
                continue
            ax.errorbar(d['run'].map(xpos) + off, d['value'], d['err_sym'],
                        fmt='-', marker=pmarker[p], ms=MS, capsize=3,
                        color=COLORS[s], label=f'{s}: {p}')

    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(runs, rotation=45, ha='right')
    ax.set_ylim(0., 0.016)
    ax.grid()


# ---------- combined plot: all signals ----------
fig, ax = plt.subplots(figsize=(16, 4))
draw(ax, signals, dodge=0.12)
ax.set_title('all signal models: ' + ', '.join(signals))

sig_handles = [Line2D([], [], color=COLORS[s], ls='-', label=s) for s in signals]
par_handles = [Line2D([], [], color='gray', ls='-', marker=pmarker[p], ms=MS + 2, label=p)
               for p in params]
leg1 = ax.legend(handles=sig_handles, title='signal', loc='upper left')
ax.add_artist(leg1)
ax.legend(handles=par_handles, title='param', loc='upper right')

fig.savefig(f'./{args.resdir}/eps_vs_run_all.png', bbox_inches='tight')
plt.close(fig)

# ---------- individual plots: one per signal ----------
for s in signals:
    fig, ax = plt.subplots(figsize=(16, 4))
    draw(ax, [s])
    ax.set_title(f'signal model: {s}')
    ax.legend(title='param', labels=params,
              handles=[Line2D([], [], color=COLORS[s], ls='-', marker=pmarker[p], ms=MS + 2)
                       for p in params])
    fig.savefig(f'./{args.resdir}/eps_vs_run_{s}.png', bbox_inches='tight')
    plt.close(fig)