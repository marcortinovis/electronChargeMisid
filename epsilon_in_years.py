import os
import re
import sys
import pandas as pd
import argparse
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description="Plot data-driven electron charge misidentification rates along the eras")
parser.add_argument("--resdir", default='data_fit/data_fit_results', help="results directory to plot (default: data_fit_results)")
parser.add_argument("--outdir", default='eps_in_years', help="output directory for the plots (default: eps_in_years)")
args = parser.parse_args()

# fit results -> summary_eps.csv ; MC truth (rate_from_mc.py --merge) -> summary_eps_mc.csv
IN_CSV = next((f'./{args.resdir}/{n}' for n in ('summary_eps.csv', 'summary_eps_mc.csv')
               if os.path.exists(f'./{args.resdir}/{n}')), None)
if IN_CSV is None:
    sys.exit(f"no summary_eps.csv or summary_eps_mc.csv in {args.resdir}")
SIGNALS = ['voigt', 'dcb', 'bwdcb']
COLORS = dict(zip(SIGNALS, ['indianred', 'cornflowerblue', 'darkseagreen']))   # color = signal
MARKERS = ['o', 's', '^', 'v', 'D', 'P', 'X', '*', '<', '>']                   # marker = parameter
MS = 3                                                                         # small markers
NOSIGNAL = 'counting'                                                          # placeholder series name when there is no signal model
COLORS[NOSIGNAL] = 'black'
PCOLORS = plt.get_cmap('tab10').colors                                         # color = parameter (only when there is no signal)


def natkey(s):
    """natural sort: eps_2 < eps_10"""
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', str(s))]


df = pd.read_csv(IN_CSV)

# ---------- fit-based (has signal models) or counting-based (no signal column)? ----------
has_signal = 'signal' in df.columns and df['signal'].notna().any()

if has_signal:
    signals = [s for s in SIGNALS if s in df['signal'].unique()]
    if not signals:
        sys.exit(f"none of {SIGNALS} found; available: {sorted(df['signal'].dropna().unique())}")
    df = df[df['signal'].isin(signals)].copy()
else:
    df = df.copy()
    df['signal'] = NOSIGNAL
    signals = [NOSIGNAL]

# ---------- column conventions: fit csv (run, err_sym) vs MC csv (year, err_sym; older MC csv had no errors) ----------
xcol = next((c for c in ('run', 'year', 'tag') if c in df.columns), None)
if xcol is None:
    sys.exit(f"no era column (run/year/tag) found; columns: {list(df.columns)}")
df[xcol] = df[xcol].astype(str)
errcol = 'err_sym' if 'err_sym' in df.columns else None

# ---------- one set of plots per variable (eta, pt, ...) and per tight_charge, if present ----------
group_cols = []
if 'variable' in df.columns:
    group_cols.append('variable')
if 'tight_charge' in df.columns and df['tight_charge'].nunique() > 1:
    group_cols.append('tight_charge')

runs = sorted(df[xcol].unique())              # alphabetical = chronological (Run2022C.., 2022 < 2022EE < 2023 < 2023BPix < 2024)
xpos = {r: k for k, r in enumerate(runs)}

os.makedirs(args.outdir, exist_ok=True)   # make sure the output dir exists (needed for both plots and csv)

dirtag = args.resdir.split('/')[-1]

# ---------- csv of the plotted data ----------
out_df = df.copy()
out_df['x'] = out_df[xcol].map(xpos)
out_df = out_df.sort_values(group_cols + ['signal', 'param', 'x']).reset_index(drop=True)
if not has_signal:
    out_df = out_df.drop(columns='signal')     # don't write the placeholder column
out_df.to_csv(f'./{args.outdir}/eps_vs_run_{dirtag}.csv', index=False)


def plot_group(g, name, extra_title):
    """All the original plots, for one subset g of the data (one variable / tight_charge)."""
    params = sorted(g['param'].unique(), key=natkey)
    pmarker = {p: MARKERS[k % len(MARKERS)] for k, p in enumerate(params)}
    pcolor = {p: PCOLORS[k % len(PCOLORS)] for k, p in enumerate(params)}

    # legend text: param name (+ bin range when the csv has it)
    plabel = {}
    for p in params:
        row = g[g['param'] == p].iloc[0]
        if 'var_lo' in g.columns and 'var_hi' in g.columns:
            plabel[p] = f"{p}: {row['var_lo']:g}-{row['var_hi']:g}"
        else:
            plabel[p] = p

    def color(s, p):
        # color = signal when fitted; color = parameter when there is no signal
        return COLORS[s] if has_signal else pcolor[p]

    def draw(ax, sigs, dodge=0.0):
        """Draw all (signal, param) series; x is shifted slightly per signal to avoid overlap."""
        for i, s in enumerate(sigs):
            off = (i - (len(sigs) - 1) / 2) * dodge
            for p in params:
                d = g[(g['signal'] == s) & (g['param'] == p)]
                if d.empty:
                    continue
                ax.errorbar(d[xcol].map(xpos) + off, d['value'],
                            d[errcol] if errcol else None,
                            fmt='-', marker=pmarker[p], ms=MS, capsize=3,
                            color=color(s, p), label=f'{s}: {p}' if has_signal else p)

        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels(runs, rotation=45, ha='right')
        ax.set_ylim(0., 0.016)
        ax.grid()

    sfx = f'_{name}' if name else ''
    suffix_title = f' ({extra_title})' if extra_title else ''

    # ---------- combined plot (all signals, or the single counting series) ----------
    fig, ax = plt.subplots(figsize=(16, 4))
    draw(ax, signals, dodge=0.12 if has_signal else 0.0)

    par_handles = [Line2D([], [], color='gray' if has_signal else pcolor[p], ls='-',
                          marker=pmarker[p], ms=MS + 2, label=plabel[p])
                   for p in params]

    if has_signal:
        ax.set_title('all signal models: ' + ', '.join(signals) + suffix_title)
        sig_handles = [Line2D([], [], color=COLORS[s], ls='-', label=s) for s in signals]
        leg1 = ax.legend(handles=sig_handles, title='signal', loc='upper left')
        ax.add_artist(leg1)
        ax.legend(handles=par_handles, title='param', loc='upper right')
        out_png = f'./{args.outdir}/eps_vs_run_all{sfx}_{dirtag}.png'
    else:
        ax.set_title('counting method (no signal model)' + suffix_title)
        ax.legend(handles=par_handles, title='param', loc='upper left', ncol=3)
        out_png = f'./{args.outdir}/eps_vs_run{sfx}_{dirtag}.png'

    fig.savefig(out_png, bbox_inches='tight', dpi=300)
    plt.close(fig)

    # ---------- individual plots: one per signal (only meaningful when signals exist) ----------
    if has_signal:
        for s in signals:
            fig, ax = plt.subplots(figsize=(16, 4))
            draw(ax, [s])
            ax.set_title(f'signal model: {s}' + suffix_title)
            ax.legend(title='param',
                      handles=[Line2D([], [], color=COLORS[s], ls='-', marker=pmarker[p],
                                      ms=MS + 2, label=plabel[p])
                               for p in params])
            fig.savefig(f'./{args.outdir}/eps_vs_run_{s}{sfx}_{dirtag}.png', bbox_inches='tight', dpi=300)
            plt.close(fig)


if group_cols:
    for key, g in df.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        name = '_'.join(f'{c}{v}' if c == 'tight_charge' else str(v) for c, v in zip(group_cols, key))
        title = ', '.join(f'{c}={v}' for c, v in zip(group_cols, key))
        plot_group(g, name, title)
else:
    plot_group(df, '', '')