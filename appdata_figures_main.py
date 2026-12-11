'''
Main-manuscript figure panels (stitched in Inkscape).
Converted from the former appdata_vis_tea_main.ipynb; every figure is a registered function (appdata_figures.py runs them).
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from matplotlib import colors as mcolors
import os
import math
import colorsys
from scipy.stats import gaussian_kde
import plotly.express as px
from matplotlib.lines import Line2D
import appdata_vis_common as V

TEA_SUFFIX = V.TEA_SUFFIX  # set by appdata_figures.run

# impurity-class panels: marker style per product dataset; classes with fewer solute pairs are not shown
DSET1_STYLE = {'fda': dict(marker='o', color=V.DSET1_COLORS['fda']), 'uspto_p': dict(marker='s', color=V.DSET1_COLORS['uspto_p'])}
MIN_PAIRS = 10


def opti_data():
    '''Optimization screening results (Acetonitrile), the screened pairs and their colors.'''
    opti = V.load_opti(solvents=['Acetonitrile'], suffix=TEA_SUFFIX)
    opti_pairs = [p for p in [V.pair_id(*dp) for dp in V.DATASET_PAIRS] if p in set(opti['pair'])]
    pair_colors = dict(zip(opti_pairs, V.categorical(len(opti_pairs))))
    return opti, opti_pairs, pair_colors


def pair_stats():
    '''Replicate statistics per pair (V.uncertainty_statistics, cached csv).'''
    return V.uncertainty_statistics(TEA_SUFFIX, 'combo')


def get_text_color(rgb):
    # Perceived luminance (0 = black, 1 = white)
    r, g, b = rgb[:3]
    return 'white' if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else 'black'

membrane_c, thermal_c, grey = (to_rgba(V.TECH_COLORS['nanofiltration']), to_rgba(V.TECH_COLORS['extraction']),
                               to_rgba(V.GREY))


inner_colors = np.array([
    [*membrane_c[:3], 0.75],  # Binary CNF (Ternary CNF group)
    [*membrane_c[:3], 0.5],   # NES (Ternary CNF group)
    [*thermal_c[:3], 0.75],  # EVA (Ternary CNF group)
    grey,                   # None (Ternary CNF group)
    [*membrane_c[:3], 0.75],  # Binary CNF (Extraction group)
    [*membrane_c[:3], 0.5],   # NES (Extraction group)
    [*thermal_c[:3], 0.75],  # EVA (Extraction group)
    grey,                   # None (Extraction group)
])

INNER = ['cnf_cnf', 'cnf_coupled', 'cnf_eva', 'cnf_non', 'ext_cnf', 'ext_coupled', 'ext_eva', 'ext_non']  # bottom to top

inner_labels = ['Binary CNF (Ternary)', 'NES (Ternary)', 'EVA (Ternary)', 'None (Ternary)',
                'Binary CNF (Extraction)', 'NES (Extraction)', 'EVA (Extraction)', 'None (Extraction)']

# technology column of all (valid) records, bottom to top: only NF feasible, NF preferred, extraction preferred,
# only extraction feasible, infeasible. Only-NF / only-extraction hatched in the technology colours (as in SI F);
# NF / extraction preferred = both feasible and that ternary technology best. The process column breaks down the
# preferred (both feasible) part, connected by dashed lines.
TECH_COLUMN = [('only_nf', V.FEASIBILITY_LABELS['only_nf'], membrane_c, '////'),
               ('nf_preferred', 'NF preferred\n(both feasible)', membrane_c, None),
               ('ext_preferred', 'Extraction preferred\n(both feasible)', thermal_c, None),
               ('only_ext', V.FEASIBILITY_LABELS['only_ext'], thermal_c, '////'),
               ('infeasible', V.FEASIBILITY_LABELS['infeasible'], grey, None)]

# technology-bar grid: one row per product dataset, one column per impurity dataset (the reaction impurities -I
# at the end of the API-P and Synthetic-P rows)
# A cell is an impurity dataset (product = row) or an explicit (product, impurity) pair, titled with the full pair.
TECH_GRID_SI = [   # all pairs (SI J)
    ('fda', ['retro', 'catalyst', 'genotoxic', 'fda_i']),
    ('uspto_p', ['uspto_r', 'catalyst', 'genotoxic', 'uspto_i']),
    ('coconut', ['pollutants', 'surfs', 'ppps']),
    ('pigs', ['pollutants', 'surfs', 'ppps']),
]
TECH_GRID = [      # main figure: reaction pairs + Naturals as the fourth column
    ('fda', ['retro', 'catalyst', 'fda_i', ('coconut', 'pollutants')]),
    ('uspto_p', ['uspto_r', 'catalyst', 'uspto_i', ('coconut', 'ppps')]),
]

_TECH_COLUMN_STATS = {}


def tech_column_stats():
    '''Shares (%) of TECH_COLUMN classes among all valid records, per pair: (mean, SD over replicates) frames.'''
    if not _TECH_COLUMN_STATS:
        df = V.load_all(TEA_SUFFIX)
        cls = V.feasibility_class(df)
        cat = V.tech_category(df)
        both = cls == 'both'
        key = pd.Series(np.select([cls == 'only_nf', both & cat.str.startswith('cnf'), both & cat.str.startswith('ext'),
                                   cls == 'only_ext', cls == 'infeasible'],
                                  ['only_nf', 'nf_preferred', 'ext_preferred', 'only_ext', 'infeasible'], 'other'),
                        index=df.index)
        rep = (pd.crosstab([df['pair'], df['sample_idx']], key, normalize='index') * 100)
        rep = rep.reindex(columns=[k for k, *_ in TECH_COLUMN] + ['other'], fill_value=0)
        _TECH_COLUMN_STATS['mean'] = rep.groupby(level='pair').mean()
        _TECH_COLUMN_STATS['sd'] = rep.groupby(level='pair').std(ddof=1)
    return _TECH_COLUMN_STATS['mean'], _TECH_COLUMN_STATS['sd']


def _bar_label(ax, x, y, val, sd, color, fontsize, hatch=None):
    ax.text(x, y, f"{val:.0f}% ±{sd:.1f}", ha='center', va='center', fontsize=fontsize, color=get_text_color(color),
            bbox=dict(fc=color, ec='none', pad=0.1) if hatch else None)


def technology_panel(ax, pid, xs=(0, 0.66), width=0.54, label_min=9, fontsize=6, span=1.68):
    '''
    Two stacked bars of one pair (mean over replicates, ± SD labels):
      x0 technology of all valid records (TECH_COLUMN: only NF, NF preferred, extraction preferred, only extraction,
         infeasible); x1 best process configuration among the records where NF and extraction are both feasible.
      Dashed connectors map the preferred (both feasible) part of x0 onto the full height of x1.
    '''
    get = lambda m: V.stat_lookup(pair_stats(), pid, m)
    mean, sd = tech_column_stats()
    with mpl.rc_context({'hatch.linewidth': 0.6, 'hatch.color': 'w'}):
        bottom, pref = 0, []
        for key, _, color, hatch in TECH_COLUMN:
            val, s = mean.loc[pid, key], sd.loc[pid, key]
            ax.bar(xs[0], val, bottom=bottom, color=color, width=width, hatch=hatch,
                   edgecolor='w' if hatch else 'none', linewidth=0)
            if key in ('nf_preferred', 'ext_preferred'):
                pref += [bottom, bottom + val]
            if val > label_min:
                _bar_label(ax, xs[0], bottom + val / 2, val, s, color, fontsize, hatch)
            bottom += val
    bottom = 0
    for metric, color in zip(INNER, inner_colors):
        val, s = get(metric)
        ax.bar(xs[1], val, bottom=bottom, color=color, edgecolor=None, width=width)
        if val > label_min:
            _bar_label(ax, xs[1], bottom + val / 2, val, s, color, fontsize)
        bottom += val
    # preferred (both feasible) part -> full process column
    for y0, y1 in zip((min(pref), max(pref)), (0, 100)):
        ax.plot([xs[0] + width / 2, xs[1] - width / 2], [y0, y1], color='0.4', lw=0.4, ls='--', zorder=0)
    centre = (xs[0] + xs[1]) / 2   # fixed x span: bar width just fits a '37% ±0.2' label at 6 pt, bars centred
    ax.set_xlim(centre - span / 2, centre + span / 2)
    ax.set_ylim(0, 100)
    return lambda m: (mean.loc[pid, m], sd.loc[pid, m]) if m in mean.columns else get(m)


def technology_bars(grid, figsize, out_path, legend_frac=0.25):
    '''Technology-bar grid: rows = product datasets (row label), columns = impurity datasets (panel titles).'''
    nrows, ncols = len(grid), max(len(d2s) for _, d2s in grid)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=True, squeeze=False)
    xs = (0, 0.66)
    for r, (dset1, d2s) in enumerate(grid):
        for c in range(ncols):
            ax = axes[r, c]
            if c >= len(d2s):
                ax.axis('off')
                continue
            d1, d2 = d2s[c] if isinstance(d2s[c], tuple) else (dset1, d2s[c])
            pid = V.pair_id(d1, d2)
            get = technology_panel(ax, pid, xs)
            print(f'{pid:22s} | ' + ' | '.join(f'{k} {V.pm(*get(k))}' for k, *_ in TECH_COLUMN) +
                  f' | other {V.pm(*get("other"))} || binary CNF {V.pm(*get("binary_cnf"))} | '
                  f'coupled {V.pm(*get("coupled"))} | NF anywhere {V.pm(*get("nf_anywhere"))} % (both feasible)')
            ax.set_title(V.dset_label(d2) if d1 == dset1 else V.pair_label(d1, d2), fontsize=6, pad=2)
            ax.tick_params(axis='y', labelsize=6, length=2, pad=1)
            last_in_column = r == nrows - 1 or c >= len(grid[r + 1][1])
            ax.set_xticks(xs, labels=['Technology', 'Process'] if last_in_column else [], fontsize=6)
            ax.tick_params(axis='x', length=0, pad=2)
            if c == 0:
                ax.set_ylabel(f'{V.dset_label(dset1)}\n(% of separations)', fontsize=6)

    tech = [Patch(facecolor=col, edgecolor='w' if h else 'none', lw=0.3, hatch=h, label=lab)
            for _, lab, col, h in TECH_COLUMN]
    inner = [Patch(facecolor=inner_colors[i], label=inner_labels[i]) for i in range(len(inner_labels))]
    with mpl.rc_context({'hatch.linewidth': 0.6, 'hatch.color': 'w'}):
        free = [axes[r, c] for r, (_, d2s) in enumerate(grid) for c in range(len(d2s), ncols)]
        if free:   # one legend centred on the union of the empty cells (figure coordinates, after the layout)
            plt.tight_layout(h_pad=0.3, w_pad=0.3)
            fig.subplots_adjust(wspace=0.12)
            boxes = [f.get_position() for f in free]
            x0, x1 = min(bb.x0 for bb in boxes), max(bb.x1 for bb in boxes)
            y0, y1 = min(bb.y0 for bb in boxes), max(bb.y1 for bb in boxes)
            fig.legend(handles=tech + inner, loc='center', fontsize=6, ncol=1, frameon=False,
                       bbox_to_anchor=((x0 + x1) / 2, (y0 + y1) / 2), handlelength=1.5)
        else:      # full grid: legend below, technology column | ternary processes | extraction processes
            spacer = Patch(facecolor='none', edgecolor='none', label='')
            handles = tech + inner[:4] + [spacer] + inner[4:] + [spacer]   # columns are filled top to bottom
            fig.legend(handles=handles, loc='lower center', fontsize=6, ncol=3, frameon=False,
                       handlelength=1.5, columnspacing=1.5, bbox_to_anchor=(0.5, 0))
            plt.tight_layout(h_pad=0.3, w_pad=0.3, rect=[0, legend_frac, 1, 1])
            fig.subplots_adjust(wspace=0.12)
    V.savefig(fig, out_path)
    plt.close(fig)

dataset_pairs = [
    ('fda', 'retro'), ('uspto_p', 'uspto_r'), ('coconut', 'pollutants'), ('pigs', 'pollutants'),
    ('fda', 'catalyst'), ('uspto_p', 'catalyst'), ('coconut', 'surfs'), ('pigs', 'surfs'),
    ('fda', 'genotoxic'), ('uspto_p', 'genotoxic'), ('coconut', 'ppps'), ('pigs', 'ppps'),
]

HEATMAP_LAYOUT = {
    'left': ([('fda', 'retro', 0, 0), ('uspto_p', 'uspto_r', 0, 1), ('fda', 'catalyst', 1, 0), ('uspto_p', 'catalyst', 1, 1),
              ('fda', 'genotoxic', 2, 0), ('uspto_p', 'genotoxic', 2, 1), ('fda', 'fda_i', 3, 0), ('uspto_p', 'uspto_i', 3, 1)],
             ['fda', 'uspto_p'], ['reactants', 'catalyst', 'genotoxic', 'impurities']),
    'right': ([('coconut', 'pollutants', 0, 0), ('pigs', 'pollutants', 0, 1), ('coconut', 'surfs', 1, 0), ('pigs', 'surfs', 1, 1),
               ('coconut', 'ppps', 2, 0), ('pigs', 'ppps', 2, 1)],
              ['coconut', 'pigs'], ['pollutants', 'surfs', 'ppps']),
}

HEATMAP_ROW_LABELS = {'reactants': 'Reactants (-R)', 'impurities': 'Impurities (-I)'}


COMPACT_HEATMAP = dict(cell_cm=0.47, cell_fontsize=4.5, title_fontsize=5.5, tick_fontsize=4.7)
SUS_HEATMAP = dict(cell_cm=0.6, cell_fontsize=6, title_fontsize=6, tick_fontsize=6)   # cell size of the energy heatmaps, 6 pt
SUS_BAR_WIDTH_CM = 18 / 5   # reductions_by_region: 1/5 figure width (drawing-area height: SUS_ROW2_AREA_CM)
# three heatmaps across a full figure width (18 cm): fixed cell size (just fits '63 / ±0.4'), manual cm layout


def data_range(stats, cols, step=5):
    '''(vmin, vmax) of the pair means of the heatmap cells over the given columns, rounded outwards to step.'''
    pids = [V.pair_id(d1, d2) for pairs, _, _ in HEATMAP_LAYOUT.values() for d1, d2, _, _ in pairs]
    vals = np.array([V.stat_lookup(stats, pid, col)[0] for col in cols for pid in pids], dtype=float)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    return step * np.floor(lo / step), max(step * np.ceil(hi / step), step * np.floor(lo / step) + step)


def _heatmap_cells(ax, stats, column_to_plot, layout, cmap, vmin, vmax, dark_text, cell_fontsize):
    pairs, x_labels, y_labels = layout
    mx, sd = np.full((4, 2), np.nan), np.full((4, 2), np.nan)
    for d1, d2, r, c in pairs:
        mx[r, c], sd[r, c] = V.stat_lookup(stats, V.pair_id(d1, d2), column_to_plot)
    im = ax.imshow(mx, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    ax.set_xticks(np.arange(len(x_labels)), labels=[V.dset_label(x) for x in x_labels])
    ax.set_yticks(np.arange(len(y_labels)), labels=[HEATMAP_ROW_LABELS.get(y, V.dset_label(y)) for y in y_labels])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(mx.shape[0]):
        for j in range(mx.shape[1]):
            if np.isfinite(mx[i, j]):
                color = "k" if dark_text(mx[i, j], vmin, vmax) else "w"
                ax.text(j, i, f'{mx[i, j]:.0f}\n±{sd[i, j]:.1f}', ha="center", va="center", color=color,
                        fontsize=cell_fontsize, linespacing=0.9)
    return im


def pair_heatmap(stats, column_to_plot, plot_title, vmin, vmax, out_path, cmap=V.SEQ_CMAP, figsize=(9 / 2.45 * 2, 5 / 2.45),
                 dark_text=lambda v, vmin, vmax: v >= (vmax - vmin) * 0.6 + vmin, cbar_label='%', cell_fontsize=5.5,
                 title_fontsize=None, tick_fontsize=None, cell_cm=None, colorbar=True):
    '''
    Solute-type heatmaps (mean over replicates), cells annotated with mean and ± SD; empty cells blank.
    cell_cm: compact layout, square cells of this size (cm), panels placed next to their measured tick labels and a
    single colorbar (both panels share the scale); the figure size follows from the content. Otherwise figsize with
    constrained layout and one colorbar per panel.
    '''
    if cell_cm is None:
        fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
        for ax, layout in zip(axes, HEATMAP_LAYOUT.values()):
            im = _heatmap_cells(ax, stats, column_to_plot, layout, cmap, vmin, vmax, dark_text, cell_fontsize)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
        fig.suptitle(plot_title, fontsize=title_fontsize)
        V.savefig(fig, out_path)
        plt.close(fig)
        return

    cm = 1 / 2.54
    rc = {'xtick.labelsize': tick_fontsize, 'ytick.labelsize': tick_fontsize, 'axes.labelsize': tick_fontsize,
          'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.major.pad': 1, 'ytick.major.pad': 1}
    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(10 * cm, 6 * cm))   # resized below
        axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in range(2)]
        for ax, layout in zip(axes, HEATMAP_LAYOUT.values()):
            im = _heatmap_cells(ax, stats, column_to_plot, layout, cmap, vmin, vmax, dark_text, cell_fontsize)
        if colorbar:
            cax = fig.add_axes([0, 0, 0.1, 0.1])
            cb = fig.colorbar(im, cax=cax, label=cbar_label)
            cb.ax.tick_params(length=2, pad=1)
        title = fig.suptitle(plot_title, fontsize=title_fontsize)
        r = fig.canvas.get_renderer()
        ext = lambda artists, dim: max((a.get_window_extent(r).width if dim == 'w' else a.get_window_extent(r).height)
                                       for a in artists if a.get_text()) / fig.dpi / cm   # cm
        ylab = [ext(ax.get_yticklabels(), 'w') + 0.15 for ax in axes]     # labels + tick
        xlab = max(ext(ax.get_xticklabels(), 'h') for ax in axes) + 0.15
        cbar_w = 0.2 + 0.08 + ext(cb.ax.get_yticklabels(), 'w') + 0.12 + ext([cb.ax.yaxis.label], 'w') if colorbar else -0.15
        title_h = ext([title], 'h') + 0.1
        pw, ph = 2 * cell_cm, 4 * cell_cm
        gap, pad = 0.1, 0.06
        W = pad + ylab[0] + pw + gap + ylab[1] + pw + 0.15 + cbar_w + pad
        H = pad + xlab + ph + title_h + pad
        fig.set_size_inches(W * cm, H * cm)
        x = pad
        for ax, yl in zip(axes, ylab):
            x += yl
            ax.set_position([x / W, (pad + xlab) / H, pw / W, ph / H])
            x += pw + gap
        if colorbar:
            cax.set_position([(x - gap + 0.15) / W, (pad + xlab) / H, 0.2 / W, ph / H])
        title.set_y(1 - pad / H)
        title.set_va('top')
        print(f'  {os.path.basename(out_path)}: {W:.2f} x {H:.2f} cm')
        V.savefig(fig, out_path)
        plt.close(fig)


@V.figure('main_overview', 'Headline metrics: energy reduction, NF shares, solvent reduction (printed)')
def main_overview():
    '''Headline metrics: energy reduction, NF shares, solvent reduction (printed) [notebook cell 0]'''
    # TEA results to visualise: suffix written by appdata_tea.py from --cratio-0/--cratio-target
    # ('_10_to_100' or '_10_to_1000'). Used for TEA, statistics and country files.

    # Shared helpers (appdata_vis_common.py): loading, replicate statistics, formatting.
    # Uncertainty convention: every metric is computed on each replicate dataset (sample_idx = one parameter
    # sample of rejection / solubility / partition for every solute pair) and reported as mean ± SD over the
    # replicates. Tables are cached in results_appdata/tea_statistics/uncertainty_*{TEA_SUFFIX}.csv (~1 min to
    # build); rebuilt automatically when a TEA file is newer (REFRESH_STATS = True forces it).

    for metric, label in [('avg_e_win', 'energy reduction'), ('ternary_cnf', 'ternary NF share'),
                          ('nf_anywhere', 'NF anywhere in process'), ('avg_solvent_reduction', 'solvent consumption reduction')]:
        print(f'Overall {label} (mean over pairs): {V.pm(*V.overall(metric, TEA_SUFFIX))} %')


@V.figure('main_2_top4', 'Sampling and rejection: top-4 best membranes per solvent (grouped bars)')
def main_2_top4():
    '''Sampling and rejection: top-4 grouped bars [notebook cell 2]'''
    solvents = V.SOLVENTS
    mem_df = V.load_all(TEA_SUFFIX, columns=['sample_idx', 'membrane'])

    # Membrane frequency per solvent and replicate -> mean ± SD over replicates
    shares = (mem_df.groupby(['solvent', 'sample_idx'])['membrane'].value_counts(normalize=True).mul(100)
              .unstack(fill_value=0))
    mem_mean = shares.groupby(level='solvent').mean()
    mem_sd = shares.groupby(level='solvent').std(ddof=1)

    # Top 4 membranes per solvent (only membranes that are selected at all)
    top_membranes_per_solvent = {}
    for sol in solvents:
        s = mem_mean.loc[sol].sort_values(ascending=False)
        top_membranes_per_solvent[sol] = s[s > 0].head(4)
    all_top_membranes = sorted(set().union(*[s.index for s in top_membranes_per_solvent.values()]))
    membrane_colors = dict(zip(all_top_membranes, V.categorical(len(all_top_membranes))))

    fig, ax = plt.subplots(figsize=(FIG2_TOP4_WIDTH_CM / 2.54, 5 / 2.54))
    x_positions = np.arange(len(solvents))
    bar_width = 0.2

    for i, sol in enumerate(solvents):
        top_counts = top_membranes_per_solvent[sol]
        n_bars = len(top_counts)
        offsets = np.linspace(-(n_bars-1)/2, (n_bars-1)/2, n_bars) * bar_width
        print(sol)
        for offset, (mem, freq) in zip(offsets, top_counts.items()):
            sd = mem_sd.loc[sol, mem]
            print(f'  {mem:10s} {V.pm(freq, sd)} %')
            ax.bar(x_positions[i] + offset, freq, width=bar_width, color=membrane_colors[mem], edgecolor='none',
                   linewidth=0, label=mem, yerr=sd, error_kw=dict(elinewidth=0.5, capsize=1, capthick=0.5))

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=5, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.01),
              frameon=False, handlelength=1.2, columnspacing=0.8, borderaxespad=0)   # above the plot
    ax.set_xticks(x_positions)
    ax.set_xticklabels([V.abbr(s) for s in solvents], rotation=45, ha='right')
    ax.set_ylabel('Frequency (%)')
    plt.tight_layout()
    V.set_axes_height(fig, FIG2_BOTTOM_AXES_CM)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_sampling_and_rejection/top4_grouped_ordered')
    plt.close(fig)


@V.figure('main_2_examples', 'Sampling and rejection: example pairs with the highest rejection selectivity / similarity (printed)')
def main_2_examples():
    '''Sampling and rejection: example pairs with the highest rejection selectivity / similarity (printed) [notebook cell 3]'''
    sol = "Acetonitrile"

    dataset_pairs = [
        ('fda', 'retro'), ('uspto_p', 'catalyst'),('pigs', 'pollutants')
    ]

    dfs = {}
    for dset1, dset2 in dataset_pairs:
        df = V.read_tea(f'results_appdata/tea/{dset1}_{dset2}_{sol}{TEA_SUFFIX}_results.csv')

        df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1)]

        # Compute rejection selectivity as described
        REJSEL1 = np.array([
            np.divide((1 - np.array(df['solute_rejection_1'])),
                        (1 - np.array(df['solute_rejection_2'])))
        ])
        REJSEL2 = np.array([
            np.divide((1 - np.array(df['solute_rejection_2'])),
                        (1 - np.array(df['solute_rejection_1'])))
        ])
        REJSELS = np.transpose(np.concatenate((REJSEL1, REJSEL2), axis=0))
        REJSEL = np.log10(np.max(REJSELS, axis=1))

        df['rejection_selectivity'] = REJSEL
        dfs[(dset1,dset2)] = df

    df0 = dfs[('uspto_p', 'catalyst')]
    top_row = df0.loc[df0["rejection_selectivity"].idxmax()]
    print(top_row['solute_smiles_1'], top_row['solute_smiles_2'])
    print(top_row['rejection_selectivity'])

    df1 = dfs[('pigs', 'pollutants')]
    top_row = df1.loc[df1["similarity"].idxmax()]
    print(top_row['solute_smiles_1'], top_row['solute_smiles_2'])
    print(top_row['rejection_selectivity'])


@V.figure('main_2_bars', 'Sampling and rejection: similarity / log rejection selectivity boxplots per pair + driver correlations')
def main_2_bars():
    '''
    Fig. 2: distribution of the similarity and of the log rejection selectivity over the solute pairs of each dataset
    pair (Acetonitrile). Boxes: quartiles and median, whiskers 5th-95th percentile (outliers not drawn); log rejection
    selectivity per solute pair averaged over the replicates. Black error bar on the rejection-selectivity median:
    SD of the median over the replicates (input uncertainty); similarity is a property of the solute pair (no
    uncertainty). [notebook cell 4]
    '''
    sol = 'Acetonitrile'
    dataset_pairs = V.DATASET_PAIRS

    df_sol = V.load_all(TEA_SUFFIX, solvents=[sol])
    df_sol = df_sol.assign(rejsel=V.log_rejection_selectivity(df_sol))

    pair_ids = [V.pair_id(d1, d2) for d1, d2 in dataset_pairs]
    per_solute = df_sol.groupby(['pair', 'pair_idx']).agg(sim=('similarity', 'first'), rejsel=('rejsel', 'mean'))
    rep_median = df_sol.groupby(['pair', 'sample_idx'])['rejsel'].median().groupby(level='pair')
    med_mean, med_sd = rep_median.mean().reindex(pair_ids), rep_median.std(ddof=1).reindex(pair_ids)
    sims = [per_solute.loc[p, 'sim'].dropna().to_numpy() for p in pair_ids]
    rejs = [per_solute.loc[p, 'rejsel'].dropna().to_numpy() for p in pair_ids]
    for pid, sv, rv, m, sd in zip(pair_ids, sims, rejs, med_mean, med_sd):
        print(f'{pid:22s} n={len(sv):5d} | similarity median {np.median(sv):.3f} | '
              f'log rejection selectivity median {V.pm(m, sd, "{:.3f}")} (IQR {np.percentile(rv, 25):.3f}-{np.percentile(rv, 75):.3f})')

    x = np.arange(len(pair_ids))
    w, off = 0.34, 0.19
    box_kw = dict(widths=w, whis=(5, 95), showfliers=False, patch_artist=True, medianprops=dict(color='k', lw=0.6),
                  whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    sim_color, rej_color = V.OKABE_ITO['bluish_green'], V.OKABE_ITO['blue']

    # rank correlations with the rejection selectivity per pair (appdata_geo.py drivers step), same x positions
    corr = rejection_driver_correlations().set_index('pair').reindex(pair_ids)
    with pd.option_context('display.width', 200):
        print(corr.drop(columns='label').round(2).to_string())
    series = [('rho_mw', '$r_s$: |log MW ratio|', V.OKABE_ITO['vermillion']),
              ('rho_tan_mw', '$r_s$: Tanimoto (MW fixed)', V.OKABE_ITO['orange']),
              ('rho_geo_mw_tan', '$r_s$: geometry (MW, Tanimoto fixed)', V.OKABE_ITO['reddish_purple'])]

    # MW ratio (solute 1 / solute 2) per solute pair, as in the rejection-driver panels (appdata_geo)
    mws = [rejection_driver_data(d1, d2)['MW_ratio'].to_numpy() for d1, d2 in dataset_pairs]
    for pid, mv in zip(pair_ids, mws):
        print(f'{pid:22s} MW ratio median {np.median(mv):.2f} (5-95 %: {np.percentile(mv, 5):.2f}-{np.percentile(mv, 95):.2f})')

    fig, (ax1, ax4, ax3) = plt.subplots(3, 1, figsize=(FIG2_BARS_WIDTH_CM / 2.54, 9 / 2.54), sharex=True,
                                        gridspec_kw=dict(height_ratios=[FIG2_TOP_AXES_CM, FIG2_CORR_AXES_CM,
                                                                        FIG2_CORR_AXES_CM]))
    ax1.boxplot(sims, positions=x - off, boxprops=dict(lw=0.5, facecolor=sim_color), **box_kw)
    ax1.set_ylabel('Similarity')
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    ax2.boxplot(rejs, positions=x + off, boxprops=dict(lw=0.5, facecolor=rej_color), **box_kw)
    # replicate SD of the median, drawn on the median of the box
    ax2.errorbar(x + off, [np.median(r) for r in rejs], yerr=med_sd.to_numpy(), fmt='none', ecolor='k', elinewidth=0.6, capsize=1.2, capthick=0.6,
                 zorder=5)
    ax2.set_ylabel('Log(Rejection Selectivity)')
    ax2.set_ylim(bottom=min(0, ax2.get_ylim()[0]))
    ax1.tick_params(axis='x', labelbottom=False)

    # middle: MW ratio distribution (log axis; 1 = equal MW)
    ax4.axhline(1, color='0.5', ls='--', lw=0.5, zorder=0)
    ax4.boxplot(mws, positions=x, boxprops=dict(lw=0.5, facecolor=V.OKABE_ITO['vermillion']), **box_kw)
    ax4.set_yscale('log')
    ax4.set_ylim(0.1, 10)
    ax4.set_yticks([0.1, 1, 10], labels=['0.1', '1', '10'])
    ax4.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax4.set_ylabel('MW ratio (–)')
    ax4.tick_params(axis='x', labelbottom=False)

    # bottom: Spearman correlations (MW ratio; Tanimoto at fixed MW; geometry at fixed MW and Tanimoto)
    ax3.axhline(0, color='0.5', lw=0.5, zorder=0)
    for i in x:
        ax3.plot([i] * len(series), [corr[k].iloc[i] for k, *_ in series], color='0.85', lw=0.6, zorder=1)
    for k, label, color in series:
        ax3.scatter(x, corr[k], s=8, color=color, label=label, zorder=2, edgecolors='none')
    ax3.set_ylim(-0.5, 1)
    ax3.set_yticks([-0.5, 0, 0.5])
    ax3.set_ylabel('Spearman $r_s$ (–)')
    ax3.set_xticks(x)
    ax3.set_xticklabels([V.pair_label(d1, d2) for d1, d2 in dataset_pairs], rotation=45, ha='right')
    ax3.set_xlim(-0.6, len(x) - 0.4)

    # legend columns (filled top to bottom): boxplots | correlations
    handles = [Patch(facecolor=sim_color, label='Similarity'), Patch(facecolor=rej_color, label='Log(Rejection Selectivity)'),
               Patch(facecolor='none', edgecolor='none', label='')] + ax3.get_legend_handles_labels()[0]
    ax1.legend(handles=handles, fontsize=5, frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1, borderaxespad=0.2)

    plt.tight_layout()
    V.stack_axes_heights(fig, [([ax1, ax2], FIG2_TOP_AXES_CM), ([ax4], FIG2_CORR_AXES_CM), ([ax3], FIG2_CORR_AXES_CM)])
    V.savefig(fig, f'{V.FIG_DIR}main_plot_sampling_and_rejection/bars_correlations', bbox_inches='tight')
    plt.close(fig)


# Cases for the rejection-selectivity drivers (MW ratio, geometry, Tanimoto similarity; predictive-model rejections):
# similar molecules with correlated similarity and MW ratio / dissimilar, catalysts heavier or lighter than the
# product / dissimilar, MW-driven
REJECTION_DRIVER_PAIRS = [('fda', 'retro'), ('fda', 'catalyst'), ('pigs', 'pollutants')]


def rejection_driver_data(dset1, dset2):
    '''Per solute pair: log rejection selectivity, Tanimoto, geometric distance, MW ratio (appdata_geo).'''
    import appdata_geo
    return appdata_geo.rejection_driver_data(dset1, dset2)


def rejection_driver_correlations():
    '''Rank correlations with the rejection selectivity per pair, written by appdata_geo.py (drivers step).'''
    import appdata_geo
    if not appdata_geo.DRIVERS_FILE.exists():
        appdata_geo.run_drivers()
    return pd.read_csv(appdata_geo.DRIVERS_FILE)


@V.figure('main_2_rejection_drivers', 'Sampling and rejection: MW ratio vs Tanimoto similarity, coloured by rejection selectivity (3 cases)')
def main_2_rejection_drivers():
    '''
    Fig. 2a: MW ratio (log axis) vs Tanimoto similarity for three cases, coloured by log rejection selectivity (per
    solute pair, median over the uncertainty samples, Acetonitrile). Geometric distance vs Tanimoto for all pairs:
    SI B (geo_dist_tanimoto).
    '''
    vmin, vmax = 0.0, 1.5   # ~95th percentile of the three cases; 0.3-4.4 % of the pairs above (arrow)
    fig, axes = plt.subplots(1, len(REJECTION_DRIVER_PAIRS), figsize=(12 / 2.54, 4.6 / 2.54), sharex=True, sharey=True)
    for ax, (d1, d2) in zip(axes, REJECTION_DRIVER_PAIRS):
        d = rejection_driver_data(d1, d2).sort_values('log_rejsel')   # high selectivity on top
        sc = ax.scatter(d['similarity'], d['MW_ratio'], c=d['log_rejsel'], s=3, alpha=0.6, cmap=V.SEQ_CMAP, vmin=vmin,
                        vmax=vmax, edgecolors='none', rasterized=True)
        ax.axhline(1, color='0.5', ls='--', lw=0.5, zorder=0)
        ax.set_title(V.pair_label(d1, d2), fontsize=6, pad=2)
        ax.set_xlabel('Tanimoto similarity (–)')
    axes[0].set_ylabel('MW ratio (–)')
    axes[0].set_yscale('log')
    axes[0].set_ylim(0.1, 10)
    axes[0].set_yticks([0.1, 1, 10], labels=['0.1', '1', '10'])
    axes[0].yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axes[0].set_xlim(-0.03, 1.03)
    plt.tight_layout(w_pad=0.4, rect=[0, 0, 0.87, 1])
    cax = fig.add_axes([0.885, axes[-1].get_position().y0, 0.018, axes[-1].get_position().height])
    cb = fig.colorbar(sc, cax=cax, extend='max')
    cb.solids.set_alpha(1)
    cb.set_label('log rejection selectivity (–)')
    V.set_axes_height(fig, FIG2_TOP_AXES_CM)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_sampling_and_rejection/rejection_drivers', svg_dpi=600)
    plt.close(fig)


@V.figure('main_3_technologies', 'Technology selection: technology distribution bars')
def main_3_technologies():
    '''Technology selection: technology distribution bars [notebook cell 8]'''
    # Okabe-Ito: membrane (NF) blue, conventional (extraction / evaporation) orange, none grey


    technology_bars(TECH_GRID, (18 / 2.54, 9 / 2.54), f'{V.FIG_DIR}main_plot_technology_selection/technologies_bars')


@V.figure('main_3_similarity', 'Technology selection: technology distribution by similarity level, per pair')
def main_3_similarity():
    '''Technology selection: similarity bars [notebook cell 10]'''
    def set_alpha(color, alpha=1.0):
        r, g, b = mcolors.to_rgb(color)
        return (r, g, b, max(0, min(1, alpha)))

    dataset_pairs = [
        ('fda', 'retro'), ('uspto_p', 'uspto_r'), ('coconut', 'pollutants'), ('pigs', 'pollutants'),
        ('fda', 'catalyst'), ('uspto_p', 'catalyst'), ('coconut', 'surfs'), ('pigs', 'surfs'),
        ('fda', 'genotoxic'), ('uspto_p', 'genotoxic'), ('coconut', 'ppps'), ('pigs', 'ppps'),
    ]
    solvent = 'Acetonitrile'
    similarity_levels = ['low', 'average', 'high']

    # % of separations with ternary NF / with NF anywhere (binary or ternary), per replicate
    df_sol = V.load_all(TEA_SUFFIX, solvents=[solvent])
    df_sol = df_sol[V.both_feasible(df_sol)]  # technology shares where both technologies are feasible (as Fig. 3)
    cat = V.tech_category(df_sol)
    is_tern = cat.str.startswith('cnf')
    df_sol = df_sol.assign(ternary=100.0 * is_tern, binary_or_ternary=100.0 * (is_tern | cat.isin(['ext_cnf', 'ext_coupled'])))
    rep = df_sol.groupby(['pair', 'similarity_level', 'sample_idx'])[['ternary', 'binary_or_ternary']].mean()
    sim_mean = rep.groupby(level=['pair', 'similarity_level']).mean()
    sim_sd = rep.groupby(level=['pair', 'similarity_level']).std(ddof=1)
    for (pid, lvl), row in sim_mean.iterrows():
        sd = sim_sd.loc[(pid, lvl)]
        print(f'{pid:22s} {lvl:8s} ternary NF {V.pm(row.ternary, sd.ternary, "{:.0f}")} % | '
              f'binary or ternary NF {V.pm(row.binary_or_ternary, sd.binary_or_ternary, "{:.0f}")} %')

    fig, axes = plt.subplots(3, 4, figsize=(10 / 2.45, 9 / 2.45), sharey=True)
    axes = axes.flatten()
    colors = V.SIMILARITY_COLORS
    bar_width, gap = 0.35, 0.05
    err = dict(elinewidth=0.5, capsize=1, capthick=0.5)

    for idx, (dset1, dset2) in enumerate(dataset_pairs):
        ax = axes[idx]
        pid = V.pair_id(dset1, dset2)
        for j, lvl in enumerate(similarity_levels):
            m, s = sim_mean.loc[(pid, lvl)], sim_sd.loc[(pid, lvl)]
            ax.bar(j - bar_width/2 - gap/2, m.ternary, yerr=s.ternary, width=bar_width,
                   color=set_alpha(colors[lvl], 0.4), edgecolor='black', error_kw=err)
            ax.bar(j + bar_width/2 + gap/2, m.binary_or_ternary, yerr=s.binary_or_ternary, width=bar_width,
                   color=set_alpha(colors[lvl], 1), edgecolor='black', error_kw=err)
        ax.set_title(V.pair_label_from_id(pid, sep=' /\n'), fontsize=5, pad=2, linespacing=0.95)
        ax.set_ylim(0, 100)
        ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

    fig.text(0.005, 0.55, "Separations, both feasible (%)", va='center', rotation='vertical', fontsize=6)
    handles = []
    for lvl in similarity_levels:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=set_alpha(colors[lvl], 0.4), label=f"{lvl.capitalize()} – ternary NF"))
        handles.append(plt.Rectangle((0, 0), 1, 1, color=set_alpha(colors[lvl], 1),
                                     label=f"{lvl.capitalize()} – binary or ternary NF"))
    fig.legend(handles=handles, loc='lower center', fontsize=5, ncol=3)
    plt.tight_layout(rect=[0.03, 0.1, 1, 1], h_pad=0.4)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_technology_selection/similarity_bars')
    plt.close(fig)


# separation types with distinct energy-reduction vs similarity trends (reactants: wide similarity range, rising;
# organocatalysts: low similarity, high and flat; naturals / surfactants: low similarity, flat to falling)
SIMILARITY_TREND_PAIRS = [(('fda', 'retro'), V.OKABE_ITO['blue']), (('fda', 'catalyst'), V.OKABE_ITO['orange']),
                          (('coconut', 'surfs'), V.OKABE_ITO['bluish_green'])]
PANEL_SIZE = (4.95 / 2.54, 3.85 / 2.54)   # 1/3 - 1/4 figure width
FIG2_TOP_AXES_CM = 3.05      # Fig. 2 top row (rejection drivers, bars): drawing-area height
FIG2_BOTTOM_AXES_CM = 0.85 * 3.05   # Fig. 2 bottom row (top-4 membranes, membrane confidence)
FIG2_CORR_AXES_CM = 0.6 * FIG2_TOP_AXES_CM   # driver correlations below the boxplots (shared x axis)
FIG2_BARS_WIDTH_CM = 9       # boxplots + correlations panel (right column, both rows)
FIG2_TOP4_WIDTH_CM, FIG2_CONF_WIDTH_CM = 5.5, 3.5   # bottom row, left of the boxplot panel (9 cm together)
N_SCATTER = 3000                      # scatter points shown per pair (random sample; statistics use all records)
SCATTER_S = 1.5                       # marker size of both scatter panels
SCATTER_SVG_DPI = 600                 # dots rasterized in the svg at this resolution (axes, lines, text vector)


@V.figure('main_4_e_red_similarity', 'Energy: energy reduction vs Tanimoto similarity for three separation types')
def main_4_e_red_similarity():
    '''Energy reduction vs Tanimoto similarity (records where both technologies are feasible), three separation types:
    sampled records as dots, binned mean (bins with >= 100 records) as line.'''
    rng = np.random.default_rng(0)
    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    for (d1, d2), color in SIMILARITY_TREND_PAIRS:
        df = V.load_pair(d1, d2, TEA_SUFFIX, columns=['similarity', 'energy_reduction'] + V.FEASIBILITY_COLUMNS)
        df = df[V.both_feasible(df)]
        df = df[np.isfinite(df['similarity']) & np.isfinite(df['energy_reduction'])]
        e = 100 * df['energy_reduction'].clip(lower=0)
        idx = rng.choice(len(df), min(N_SCATTER, len(df)), replace=False)
        ax.scatter(df['similarity'].iloc[idx], e.iloc[idx], s=SCATTER_S, color=color, alpha=0.4, edgecolors='none',
                   rasterized=True)
        grp = e.groupby(pd.cut(df['similarity'], bins), observed=False)
        m, n = grp.mean(), grp.size()
        centres = (bins[:-1] + bins[1:]) / 2
        ok = (n >= 100).to_numpy()
        ax.plot(centres[ok], m.to_numpy()[ok], color=color, lw=1.2, marker='o', ms=2,
                label=V.pair_label(d1, d2))
        print(f'{V.pair_label(d1, d2):28s} n = {len(df)}, mean {e.mean():.1f} %, similarity '
              f'{df["similarity"].quantile(0.05):.2f}-{df["similarity"].quantile(0.95):.2f} (5-95 %), '
              f'binned means {np.round(m.to_numpy()[ok], 0)}')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Tanimoto similarity (–)')
    ax.set_ylabel('Energy reduction (%)\nboth feasible')
    leg = ax.legend(fontsize=4.5, loc='lower right', handlelength=1.2, borderpad=0.3, labelspacing=0.2,
                    frameon=True, framealpha=0.85, edgecolor='none', borderaxespad=0.2)
    leg.get_frame().set_linewidth(0)
    plt.tight_layout()
    V.savefig(fig, f'{V.FIG_DIR}main_plot_energy/e_red_similarity', svg_dpi=SCATTER_SVG_DPI)
    plt.close(fig)


@V.figure('main_4_classification', 'Energy: NF / extraction classification for API-P / Organocatalysts (SI F, panel b)')
def main_4_classification(dset1='fda', dset2='catalyst'):
    '''SI F panel b for one pair: log rejection selectivity vs |Δ log partition|, coloured by energy reduction, with
    the logistic-regression decision line (NF best vs extraction best) fitted on all records within the limits.'''
    import model.appdata_vis
    cols = ['solute_solubility_1', 'solute_solubility_2', 'solute_extractor_solubility_1', 'solute_extractor_solubility_2',
            'solute_rejection_1', 'solute_rejection_2', 'energy_reduction', 'ext_evap_energy', 'best_ternary']
    df = V.load_pair(dset1, dset2, TEA_SUFFIX, columns=cols + V.FEASIBILITY_COLUMNS)
    df = df[V.both_feasible(df)]
    df = df[(df['solute_rejection_1'] < 1) & (df['solute_rejection_2'] < 1)]
    dlogp = np.abs(np.log10(df['solute_extractor_solubility_1'] / df['solute_solubility_1'])
                   - np.log10(df['solute_extractor_solubility_2'] / df['solute_solubility_2'])).to_numpy()
    p1, p2 = 1 - df['solute_rejection_1'].to_numpy(), 1 - df['solute_rejection_2'].to_numpy()
    rejsel = np.log10(np.maximum(p1 / p2, p2 / p1))
    e = df['energy_reduction'].clip(lower=0).to_numpy().copy()
    e[np.isnan(e) & np.isinf(df['ext_evap_energy'].to_numpy())] = 1   # as SI F
    nf_best = (df['best_ternary'] == 'nanofiltration').to_numpy().astype(float)
    x_lim, y_lim = 2, 10
    keep = (rejsel <= x_lim) & (dlogp <= y_lim) & np.isfinite(rejsel) & np.isfinite(dlogp)
    x, y, e, nf_best = rejsel[keep], dlogp[keep], e[keep], nf_best[keep]
    w, b, cv, test = model.appdata_vis.class_for_energy(x, y, nf_best, len(x))
    print(f'{V.pair_label(dset1, dset2)}: {len(x)} records, decision line ΔlogΨ = {w:.2f} log(ρ) {b:+.2f}, '
          f'CV accuracy {cv:.2f}, test accuracy {test:.2f}')

    rng = np.random.default_rng(0)
    idx = rng.choice(len(x), min(N_SCATTER, len(x)), replace=False)
    fig, ax = plt.subplots(figsize=PANEL_SIZE)
    sc = ax.scatter(x[idx], y[idx], c=100 * e[idx], s=SCATTER_S, cmap=V.SEQ_CMAP, vmin=0, vmax=100, edgecolors='none',
                    alpha=0.6, rasterized=True)   # same colour scale direction as the heatmaps
    xp = np.linspace(0, x_lim, 50)
    ax.plot(xp, w * xp + b, color='k', lw=1)
    ax.set_xlim(0, x_lim)
    ax.set_ylim(0, y_lim)
    ax.set_xlabel('log(ρ) (–)')
    ax.set_ylabel('ΔlogΨ (–)')
    cb = fig.colorbar(sc, ax=ax, pad=0.03, aspect=25)
    cb.set_label('Energy reduction (%)')
    cb.solids.set_alpha(1)
    plt.tight_layout()
    V.savefig(fig, f'{V.FIG_DIR}main_plot_energy/classification_{dset1}_{dset2}', svg_dpi=SCATTER_SVG_DPI)
    plt.close(fig)


@V.figure('main_4_avg_e_win', 'Energy: energy reduction heatmap per pair')
def main_4_avg_e_win():
    '''Energy: energy reduction heatmap per pair [notebook cell 13]'''
    # (column, title, vmin, vmax, suffix)
    metrics = [
        ('avg_e_win', 'Mean molar energy demand reduction (%)', 20, 80, TEA_SUFFIX),
        ('avg_e_win', 'Mean molar energy demand reduction (%)', 20, 80, '_10_to_1000'),
        ('avg_recovery_increase', 'Mean increase in recovery (%)', 0, 10, TEA_SUFFIX),
        ('avg_recovery_for_best', 'Mean recovery with energetically optimal separation (%)', 20, 80, TEA_SUFFIX),
        ('avg_solvent_reduction', 'Mean solvent consumption reduction (%)', 0, 40, TEA_SUFFIX),
    ]
    # compact format (three per figure width), each figure on its own data-derived colour scale
    for col, title, _, _, suffix in metrics:
        stats = pair_stats() if suffix == TEA_SUFFIX else V.uncertainty_statistics(suffix, 'combo')
        vmin, vmax = data_range(stats, [col], step=1 if col == 'avg_recovery_increase' else 5)
        print(f'{col}{suffix}: scale {vmin:.0f}-{vmax:.0f} %')
        pair_heatmap(stats, col, title.replace(' (%)', '\n(%, both feasible)'), vmin, vmax,
                     f"{V.FIG_DIR}main_plot_energy/{col}{suffix}", colorbar=False,   # edited in Inkscape
                     **{**COMPACT_HEATMAP, 'cell_cm': 0.6, 'cell_fontsize': 5, 'tick_fontsize': 5.5, 'title_fontsize': 6})


@V.figure('main_4_e_demand', 'Energy: detailed energy demand')
def main_4_e_demand():
    '''Energy: detailed energy demand [notebook cell 14]'''
    mpl.rcParams['svg.fonttype'] = 'none'

    ### DATA AND STATISTICS ###

    solvent = 'Acetonitrile'

    dataset_pairs = [
        ('fda', 'catalyst'),
        ('pigs', 'surfs')
    ]

    ### PLOTTING ###
    plt.rcParams.update({"font.size": 6})
    fig, ax = plt.subplots(
        1, 2,
        figsize=(8 / 2.45, 6 / 2.45),
        sharey=True,
        tight_layout=False
    )

    # Distinct colors for each dataset pair
    colors = [V.DSET1_COLORS['fda'], V.DSET1_COLORS['pigs']]  # Okabe-Ito

    for i, (dset1, dset2) in enumerate(dataset_pairs):
        color = colors[i]
        df = V.read_tea(f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv')

        is_nan = df['nf_coupled_energy'].isna()
        is_inf = np.isinf(df['nf_coupled_energy'])
        is_zero = (df['nf_coupled_energy'] == 0)
        is_one = ((df['solute_rejection_1'] == 1) | (df['solute_rejection_2'] == 1))

        num_nan = is_nan.sum()
        num_inf = is_inf.sum()
        num_zero = is_zero.sum()
        num_one = is_one.sum()
        total = len(df)

        print(f"{dset1}_{dset2} statistics:")
        print(f"NaN: {num_nan} / {total} ({num_nan / total * 100:.2f}%)")
        print(f"Inf: {num_inf} / {total} ({num_inf / total * 100:.2f}%)")
        print(f"Zero: {num_zero} / {total} ({num_zero / total * 100:.2f}%)")
        print(f"One: {num_one} / {total} ({num_one / total * 100:.2f}%)")

        df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1)]
        df = df[~(is_nan | is_inf | is_zero)].copy()

        # Compute derived quantities
        df['log_rejection_selectivity'] = np.log10(np.maximum(
            (1 - df['solute_rejection_1']) / (1 - df['solute_rejection_2']),
            (1 - df['solute_rejection_2']) / (1 - df['solute_rejection_1'])
        ))
        df['log_E'] = np.log10(df['nf_coupled_energy'])
        # --- Scatterplots ---
        ax[0].scatter(
            df['log_rejection_selectivity'],
            df['log_E'],
            s=8,
            alpha=0.3,
            color=color,
            edgecolors='k',
            linewidths=0.0,
            label=V.pair_label(dset1, dset2)
        )

        ax[1].scatter(
            df['nf_coupled_recovery'],
            df['log_E'],
            s=8,
            alpha=0.3,
            color=color,
            edgecolors='k',
            linewidths=0.0,
            label=V.pair_label(dset1, dset2)
        )

        # Add median lines
        median_selectivity = np.median(df['log_rejection_selectivity'])
        median_recovery = np.median(df['nf_coupled_recovery'])
        median_energy = np.median(df['log_E'])

        ax[0].axvline(
            median_selectivity,
            color=color,
            linestyle='--',
            linewidth=1
        )
        ax[0].axhline(
            median_energy,
            color=color,
            linestyle='--',
            linewidth=1
        )

        ax[1].axvline(
            median_recovery,
            color=color,
            linestyle='--',
            linewidth=1
        )
        ax[1].axhline(
            median_energy,
            color=color,
            linestyle='--',
            linewidth=1
        )

        ax[0].set_xlim((0,2))
        ax[0].set_ylim((5.8,12.5))
        #ax[1].set_xlim((0,2))
        ax[1].set_ylim((5.8,12.5))

    # --- Axis labels, legend, and layout ---
    ax[0].set_xlabel(r"log$_{10}$(Rejection selectivity)")
    ax[0].set_ylabel("Log Energy demand")
    ax[0].legend(ncol=1, fontsize=5, frameon=False)

    ax[1].set_xlabel("Product recovery (--)")
    #ax[1].set_ylabel("Log Energy recovery")
    ax[1].legend(ncol=1, fontsize=5, frameon=False)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(f'{V.FIG_DIR}main_plot_energy/e_demand_detailed.png', dpi=300)
    plt.savefig(f'{V.FIG_DIR}main_plot_energy/e_demand_detailed.svg')
    V.show()
    plt.close(fig)


@V.figure('main_4_e_demand_kde', 'Energy: detailed energy demand (KDE)')
def main_4_e_demand_kde():
    '''Energy: detailed energy demand (KDE) [notebook cell 15]'''
    mpl.rcParams['svg.fonttype'] = 'none'

    def kde2d(x, y, ax, color, xlim, ylim, levels=30):
        values = np.vstack([x, y])
        kde = gaussian_kde(values)

        xx, yy = np.meshgrid(
            np.linspace(xlim[0], xlim[1], 200),
            np.linspace(ylim[0], ylim[1], 200)
        )
        grid = np.vstack([xx.ravel(), yy.ravel()])
        zz = kde(grid).reshape(xx.shape)

        ax.contourf(
            xx, yy, zz,
            levels=levels,
            cmap = mcolors.LinearSegmentedColormap.from_list(
                f"custom_{color}",
                [(1, 1, 1, 0), mcolors.to_rgba(color)]
            )
        )

    ### DATA AND STATISTICS ###

    solvent = 'Acetonitrile'

    dataset_pairs = [
        ('fda', 'catalyst'),
        ('pigs', 'surfs')
    ]

    ### PLOTTING ###
    plt.rcParams.update({"font.size": 6})
    fig, ax = plt.subplots(
        1, 2,
        figsize=(8 / 2.45, 6 / 2.45),
        sharey=True,
        tight_layout=False
    )

    # Distinct colors for each dataset pair
    colors = [V.DSET1_COLORS['fda'], V.DSET1_COLORS['pigs']]  # Okabe-Ito

    for i, (dset1, dset2) in enumerate(dataset_pairs):
        color = colors[i]
        df = V.read_tea(f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv')

        is_nan = df['nf_coupled_energy'].isna()
        is_inf = np.isinf(df['nf_coupled_energy'])
        is_zero = (df['nf_coupled_energy'] == 0)
        is_one = ((df['solute_rejection_1'] == 1) | (df['solute_rejection_2'] == 1))

        num_nan = is_nan.sum()
        num_inf = is_inf.sum()
        num_zero = is_zero.sum()
        num_one = is_one.sum()
        total = len(df)

        print(f"{dset1}_{dset2} statistics:")
        print(f"NaN: {num_nan} / {total} ({num_nan / total * 100:.2f}%)")
        print(f"Inf: {num_inf} / {total} ({num_inf / total * 100:.2f}%)")
        print(f"Zero: {num_zero} / {total} ({num_zero / total * 100:.2f}%)")
        print(f"One: {num_one} / {total} ({num_one / total * 100:.2f}%)")

        df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1)]
        df = df[~(is_nan | is_inf | is_zero)].copy()

        # Compute derived quantities
        df['log_rejection_selectivity'] = np.log10(np.maximum(
            (1 - df['solute_rejection_1']) / (1 - df['solute_rejection_2']),
            (1 - df['solute_rejection_2']) / (1 - df['solute_rejection_1'])
        ))
        df['log_E'] = np.log10(df['nf_coupled_energy'])

        kde2d(
            df['log_rejection_selectivity'].values,
            df['log_E'].values,
            ax=ax[0],
            color=color,
            xlim=(0, 2),
            ylim=(5.8, 12.5)
        )

        kde2d(
            df['nf_coupled_recovery'].values,
            df['log_E'].values,
            ax=ax[1],
            color=color,
            xlim=(df['nf_coupled_recovery'].min(), df['nf_coupled_recovery'].max()),
            ylim=(5.8, 12.5)
        )

        # Add median lines
        median_selectivity = np.median(df['log_rejection_selectivity'])
        median_recovery = np.median(df['nf_coupled_recovery'])
        median_energy = np.median(df['log_E'])

        ax[0].axvline(
            median_selectivity,
            color=color,
            linestyle='--',
            linewidth=1
        )
        ax[0].axhline(
            median_energy,
            color=color,
            linestyle='--',
            linewidth=1
        )

        ax[1].axvline(
            median_recovery,
            color=color,
            linestyle='--',
            linewidth=1
        )
        ax[1].axhline(
            median_energy,
            color=color,
            linestyle='--',
            linewidth=1
        )

        ax[0].set_xlim((0,2))
        ax[0].set_ylim((5.8,12.5))
        ax[1].set_xlim((-0.05, 1.05))
        ax[1].set_ylim((5.8,12.5))


    legend_handles = [
        Patch(facecolor=colors[i], label=V.pair_label(dset1, dset2))
        for i, (dset1, dset2) in enumerate(dataset_pairs)
    ]

    ax[0].legend(handles=legend_handles, fontsize=5, frameon=False)
    ax[1].legend(handles=legend_handles, fontsize=5, frameon=False)

    # --- Axis labels, legend, and layout ---
    ax[0].set_xlabel(r"log$_{10}$(Rejection selectivity)")
    ax[0].set_ylabel("Log Energy demand")

    ax[1].set_xlabel("Product recovery (--)")

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(f'{V.FIG_DIR}main_plot_energy/e_demand_detailed_kde.png', dpi=300)
    plt.savefig(f'{V.FIG_DIR}main_plot_energy/e_demand_detailed_kde.svg')
    V.show()
    plt.close(fig)


MAP_WIDTH_CM = 9   # country maps: half a figure width, 6 pt text


def country_map(maptype):
    '''Country reduction map (national mapping of appdata_tea, mean ± SD over replicates), style of SI N.'''
    import appdata_figures_si as S
    countries_df = V.national_reductions(TEA_SUFFIX).copy()
    # no national energy price -> no OPEX result (no data, not 0 %); GWP needs only the emission factors (all countries)
    countries_df.loc[countries_df['cost_reduction'] == 0, 'cost_reduction'] = np.nan
    col = maptype + '_reduction'
    lo, hi = countries_df[col].idxmin(), countries_df[col].idxmax()
    print('min', countries_df.loc[lo, 'country'], V.pm(countries_df.loc[lo, col], countries_df.loc[lo, col + '_sd']), '%')
    print('max', countries_df.loc[hi, 'country'], V.pm(countries_df.loc[hi, col], countries_df.loc[hi, col + '_sd']), '%')
    S.reduction_map(countries_df, col, {'co2': 'GWP', 'cost': 'OPEX'}[maptype] + ' reduction (%)',
                    f'{V.FIG_DIR}main_plot_sustainability/{maptype}_reduction_appdata', width_cm=MAP_WIDTH_CM, font_pt=6,
                    dtick={'co2': 2}.get(maptype))   # GWP: tick every 2 %


@V.figure('main_56_cost_map', 'Sustainability: country OPEX reduction map (plotly)')
def main_56_cost_map():
    '''Sustainability: country OPEX reduction map (plotly) [notebook cell 17]'''
    country_map('cost')


@V.figure('main_56_co2_map', 'Sustainability: country CO2eq reduction map (plotly)')
def main_56_co2_map():
    '''Sustainability: country CO2eq reduction map (plotly) [notebook cell 18]'''
    country_map('co2')


@V.figure('main_56_heatmaps', 'Sustainability: GWP / OPEX reduction heatmaps per region')
def main_56_heatmaps():
    '''Sustainability: GWP / OPEX reduction heatmaps per region [notebook cell 19]'''
    # Solute-type heatmaps of the GWP / OPEX reductions (pair_heatmap from the PLOT FIG 4 cell)
    # One common colour scale per kind (all regions and pairs, data range rounded outwards to 5 %), so the regional
    # heatmaps of one kind are directly comparable. Reductions over records where both technologies are feasible.
    stats = pair_stats()
    for k, kind in [('gwp', 'GWP'), ('cost', 'OPEX')]:
        cols = [f'mean_{c}_{k}_reduction' for c in V.COUNTRIES]
        vmin, vmax = data_range(stats, cols)
        print(f'{kind}: common scale {vmin:.0f}-{vmax:.0f} %')
        for c, col in zip(V.COUNTRIES, cols):
            print(f'{col}: overall {V.pm(*V.overall(col, TEA_SUFFIX))} %')
            pair_heatmap(stats, col, f'Mean {kind} reduction, {V.REGION_LABELS[c]}\n(%, both feasible)', vmin, vmax,
                         f"{V.FIG_DIR}main_plot_sustainability/{col}", cbar_label=f'{kind} reduction (%)', **SUS_HEATMAP)


@V.figure('main_8_summary', 'Summary statistics table (printed) (results_appdata/tea_statistics/summary_statistics.csv)')
def main_8_summary():
    '''Summary statistics table (printed) (results_appdata/tea_statistics/summary_statistics.csv) [notebook cell 21]'''
    dataset_pairs = V.DATASET_PAIRS
    df_sol = V.load_all(TEA_SUFFIX, solvents=['Acetonitrile'])
    median_similarity = df_sol.groupby('pair')['similarity'].median()

    # (summary column, pair_stats() metric); all in %, except the log rejection selectivity
    SUMMARY_METRICS = [
        ('nf_share_ternary_percent', 'ternary_cnf'), ('nf_share_total_percent', 'nf_anywhere'),
        ('mean_energy_reduction', 'avg_e_win'), ('mean_recovery', 'avg_recovery_for_best'),
        ('mean_additional_recovery', 'avg_recovery_increase'), ('mean_USA_gwp_reduction', 'mean_USA_gwp_reduction'),
        ('mean_USA_cost_reduction', 'mean_USA_cost_reduction'), ('mean_solvent_reduction', 'avg_solvent_reduction'),
        ('median_rejection_selectivity', 'median_log_rejsel'),
    ]
    tac = V.sus_table('statistics_by_combo', TEA_SUFFIX).set_index('pair')  # TAC: sustainability layer (both feasible)
    rows = []
    for d1, d2 in dataset_pairs:
        pid = V.pair_id(d1, d2)
        row = {'separation': pid, 'median_similarity': median_similarity.get(pid, np.nan)}
        # MW ratio heavier / lighter solute (>= 1, direction-free), median over the solute pairs
        mw = rejection_driver_data(d1, d2)['MW_ratio']
        row['median_mw_ratio'] = np.median(np.maximum(mw, 1 / mw))
        for name, metric in SUMMARY_METRICS:
            row[name], row[name + '_sd'] = V.stat_lookup(pair_stats(), pid, metric)
        row['mean_USA_tac_reduction'] = tac.loc[pid, 'USA_tac_reduction'] if pid in tac.index else np.nan
        row['mean_USA_tac_reduction_sd'] = tac.loc[pid, 'USA_tac_reduction_sd'] if pid in tac.index else np.nan
        rows.append(row)
    summary_df = pd.DataFrame(rows)

    out_path = "results_appdata/tea_statistics/summary_statistics.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"Saved summary statistics (mean and _sd over replicates) to: {out_path}")
    return summary_df


RANKING_AXES_WIDTH_CM = 14.5


@V.figure('main_8_ranking', 'Sustainability: ranking of the separations')
def main_8_ranking():
    '''Sustainability: ranking of the separations [notebook cell 22]'''
    summary_df = main_8_summary()
    mpl.rcParams['svg.fonttype'] = 'none'

    # -------------------------
    # Prepare data
    # -------------------------

    df = summary_df.copy()

    #properties = [c for c in df.columns if c != "separation"]
    properties = ['median_similarity', 'median_mw_ratio', "median_rejection_selectivity", "nf_share_ternary_percent", "nf_share_total_percent",
                  "mean_energy_reduction", "mean_USA_gwp_reduction", "mean_USA_cost_reduction", "mean_USA_tac_reduction",
                  "mean_solvent_reduction", "mean_recovery", "mean_additional_recovery"]
    labels = ['Dissimilarity', 'MW ratio', 'Rejection selectivity', 'NF as ternary (%)', 'NF in process (%)', 'Energy reduction (%)',
              'GWP reduction (USA, %)', 'OPEX reduction (USA, %)', 'TAC reduction (USA, %)', 'Solvent use reduction (%)',
              'Recovery (%)', 'Add. recovery with NF (%)']
    n_props = len(properties)
    n_seps = len(df)

    # Store ranks: {property: {separation: rank}}
    rankings = {}

    for prop in properties:
        rankings[prop] = (
            df[["separation", prop]]
            .sort_values(prop, ascending=True if prop == 'median_similarity' else False)   # set ascending=True if "lower is better"
            .reset_index(drop=True)
            .assign(rank=lambda x: x.index + 1)
            .set_index("separation")["rank"]
            .to_dict()
        )

    # -------------------------
    # Plot
    # -------------------------

    fig, ax = plt.subplots(figsize=(18 / 2.45, 6.5 / 2.45))

    x_positions = np.arange(n_props)

    styles = V.categorical_styles(n_seps)  # Okabe-Ito colours x line styles

    legend_handles = []

    for (color, ls), sep in zip(styles, df["separation"]):
        y_positions = [rankings[prop][sep] for prop in properties]

        ax.plot(
            x_positions,
            y_positions,
            linewidth=1.6,
            linestyle=ls,
            alpha=0.6,
            zorder=1,
            color=color
        )

        ax.scatter(
            x_positions,
            y_positions,
            s=9,
            zorder=2,
            color=color
        )

        # Legend handle
        legend_handles.append(
            Line2D(
                [0], [0],
                color=color,
                marker='o',
                linestyle=ls,
                linewidth=1.2,
                markersize=2.5,
                label=V.pair_label_from_id(sep)
            )
        )
    # -------------------------
    # Axes formatting
    # -------------------------

    ax.legend(
        handles=legend_handles,
        title="Separation",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=6,
        title_fontsize=6,
        handlelength=3,
        labelspacing=0.2,
        markerscale=0.75,
        borderaxespad=0
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=30, ha="right", rotation_mode="anchor", fontsize=6)
    ax.set_yticks(np.arange(1, n_seps + 1))
    ax.set_yticklabels(range(1, n_seps + 1), fontsize=6)
    ax.set_ylim(n_seps + 0.5, 0.5)  # invert: rank 1 at top

    ax.set_ylabel("Rank",fontsize=6)
    #ax.set_xlabel("Property")

    #ax.grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    # drawing area 14 cm wide (left margin kept; legend to the right, included by bbox_inches='tight')
    W_cm, H_cm = (v * 2.54 for v in fig.get_size_inches())
    p = ax.get_position()
    left = p.x0 * W_cm
    W_new = left + RANKING_AXES_WIDTH_CM + 0.3
    fig.set_size_inches(W_new / 2.54, H_cm / 2.54)
    ax.set_position([left / W_new, p.y0, RANKING_AXES_WIDTH_CM / W_new, p.height])
    plt.savefig(f"{V.FIG_DIR}main_plot_sustainability/ranking.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{V.FIG_DIR}main_plot_sustainability/ranking.svg", bbox_inches='tight')
    V.show()
    plt.close(fig)


@V.figure('main_opti_parity', 'Optimization layer: energy parity TEA vs optimized')
def main_opti_parity():
    '''Optimization layer: energy parity TEA vs optimized [notebook cell 24]'''
    opti, opti_pairs, pair_colors = opti_data()

    print('opt_status counts per pair:')
    print(opti.groupby('pair')['opt_status'].value_counts().unstack(fill_value=0).loc[opti_pairs])

    # --- O1: parity plot TEA NF route vs optimized NF route --------------------------------------------
    ok = opti[(opti['opt_status'] == 'optimal') & np.isfinite(opti['cmp_tea_nf_energy']) & np.isfinite(opti['cmp_opt_nf_energy'])]
    fig, ax = plt.subplots(figsize=(6 / 2.54, 6 / 2.54))
    for pid in opti_pairs:
        sub = ok[ok['pair'] == pid]
        ax.scatter(sub['cmp_tea_nf_energy'], sub['cmp_opt_nf_energy'], s=6, alpha=0.6, color=pair_colors[pid],
                   edgecolors='none', label=V.pair_label_from_id(pid))
        red = 100 * sub.groupby('sample_idx')['cmp_opt_nf_vs_tea_nf_reduction'].median()
        print(f'{pid:22s} median NF energy reduction by optimization: {V.pm(red.mean(), red.std(ddof=1))} % '
              f'({len(sub)} optimal records)')
    lims = np.array([min(ok['cmp_opt_nf_energy'].min(), ok['cmp_tea_nf_energy'].min()) / 2, 1e11])   # zoomed: up to 1e11
    out = (ok[['cmp_opt_nf_energy', 'cmp_tea_nf_energy']] > lims[1]).any(axis=1)
    print(f'parity: {int(out.sum())} optimal records beyond {lims[1]:.0e} J/mol (not shown)')
    ax.plot(lims, lims, 'k-', lw=0.6)
    ax.plot(lims, 0.1 * lims, 'k--', lw=0.5)
    ax.text(lims[1] / 1.5, 0.1 * lims[1] / 1.5, '−90 %', ha='right', va='top', fontsize=5)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel('TEA NF route energy (J mol$^{-1}$)')
    ax.set_ylabel('Optimized NF route energy (J mol$^{-1}$)')
    ax.legend(fontsize=5, frameon=False, markerscale=1.5, loc='upper left', bbox_to_anchor=(0, 0.93),
              handletextpad=0.1, labelspacing=0.2)   # empty upper-left corner, below the record count
    # basis: only the converged ('optimal') records of the screening (opti_overview panel 1: all screened records)
    ax.text(0.03, 0.97, f'n = {len(ok)} optimal / {len(opti)} screened', transform=ax.transAxes,
            ha='left', va='top', fontsize=5)
    plt.tight_layout()
    # drawing area as high as the opti_overview grid, 1.0 cm narrower than square (left / bottom margins kept)
    area_w = OPTI_GRID_H_CM - 1.0
    W_cm, H_cm = (v * 2.54 for v in fig.get_size_inches())
    p = ax.get_position()
    l, b, r, t = p.x0 * W_cm, p.y0 * H_cm, (1 - p.x1) * W_cm, (1 - p.y1) * H_cm
    W_new, H_new = l + area_w + r, b + OPTI_GRID_H_CM + t
    fig.set_size_inches(W_new / 2.54, H_new / 2.54)
    ax.set_position([l / W_new, b / H_new, area_w / W_new, OPTI_GRID_H_CM / H_new])
    V.savefig(fig, f'{V.FIG_DIR}main_plot_optimization/opti_energy_parity', dpi=600, svg_dpi=600, bbox_inches='tight')
    plt.close(fig)


def opti_shift_table(opti):
    '''
    Per (pair, uncertainty sample): best ternary technology shares (%) of all screened records, TEA vs optimized
    (opt_best_ternary: optimized NF energy where available, TEA NF energy otherwise), and the mean energy reduction (%)
    over the records with NF and extraction both feasible in the TEA (TEA vs optimized).
    '''
    rep = []
    for (pid, k), g in opti.groupby(['pair', 'sample_idx']):
        gb = g[V.both_feasible(g)]
        row = {'pair': pid, 'sample_idx': k,
               'e_tea': 100 * gb['energy_reduction'].mean(), 'e_opt': 100 * gb['opt_energy_reduction'].mean()}
        for t in ('nanofiltration', 'extraction', 'none'):
            row[f'tea_{t}'] = 100 * (g['best_ternary'] == t).mean()
            row[f'opt_{t}'] = 100 * (g['opt_best_ternary'] == t).mean()
        rep.append(row)
    rep = pd.DataFrame(rep)
    return rep.groupby('pair').mean(numeric_only=True), rep.groupby('pair').std(ddof=1, numeric_only=True)


# opti_overview: 2 x 2 panels (pairs on x); total drawing-area width (both columns + gap), panel height, gaps (cm)
OPTI_AREA_W_CM, OPTI_PANEL_H_CM, OPTI_COL_GAP_CM, OPTI_ROW_GAP_CM = 11.5, 2.4, 1.3, 0.25   # right column 0.5 cm narrower
OPTI_GRID_H_CM = 2 * OPTI_PANEL_H_CM + OPTI_ROW_GAP_CM   # total drawing-area height (opti_energy_parity: same)


@V.figure('main_opti_overview', 'Optimization screening: status, technology shift, NF energy vs TEA design, energy reduction')
def main_opti_overview():
    '''
    Optimization layer, 2 x 2 panels with the dataset pairs on a shared x axis (Acetonitrile):
    left column (1) screening status shares (all screened records) above (2) best ternary technology TEA vs optimized
    (all records); right column (3) NF route energy reduction of the optimized vs the TEA design (optimal records)
    above (4) mean energy reduction vs extraction, TEA vs optimized (NF and extraction both feasible in the TEA).
    Basis: docs/reports.md.
    '''
    opti, opti_pairs, pair_colors = opti_data()
    OI, FS = V.OKABE_ITO, 6
    n = len(opti_pairs)
    x = np.arange(n)

    col_w0 = (12 - OPTI_COL_GAP_CM) / 2                       # left column (5.35 cm)
    col_ws = [col_w0, col_w0 - 0.5]                           # right column 0.5 cm narrower
    left, bottom, top = 1.2, 3.3, 0.9   # margins: y labels, rotated pair labels + bottom legends, legend above the top row
    W = left + OPTI_AREA_W_CM + 0.2
    H = bottom + 2 * OPTI_PANEL_H_CM + OPTI_ROW_GAP_CM + top
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    pos = lambda c, r: [(left + c * (col_ws[0] + OPTI_COL_GAP_CM)) / W,
                        (bottom + (1 - r) * (OPTI_PANEL_H_CM + OPTI_ROW_GAP_CM)) / H, col_ws[c] / W, OPTI_PANEL_H_CM / H]
    ax1 = fig.add_axes(pos(0, 0))
    ax2 = fig.add_axes(pos(0, 1), sharex=ax1)
    ax3 = fig.add_axes(pos(1, 0), sharex=ax1)
    ax4 = fig.add_axes(pos(1, 1), sharex=ax1)
    axes = [ax1, ax2, ax3, ax4]
    legend_kw = dict(fontsize=FS, frameon=False, loc='lower left', bbox_to_anchor=(-0.01, 1.0), handlelength=1.0,
                     handletextpad=0.3, labelspacing=0.2, columnspacing=0.8, borderaxespad=0.1)

    # (1) screening status (share of all screened records)
    status_order = [('optimal', 'Optimal', OI['blue']), ('tnf_not_converged', 'Not converged', OI['yellow']),
                    ('tnf_no_init', 'No feasible init.', OI['vermillion']),
                    ('tea_copied_stage_cap', 'Stage cap', OI['sky_blue']),
                    ('tnf_infeasible', V.FEASIBILITY_LABELS['infeasible'] + ' (TNF)', V.GREY)]
    counts = opti.groupby('pair')['opt_status'].value_counts(normalize=True).mul(100).unstack(fill_value=0).reindex(opti_pairs)
    base = np.zeros(n)
    for key, label, color in status_order:
        if key not in counts:
            continue
        ax1.bar(x, counts[key], bottom=base, width=0.6, color=color, edgecolor='w', linewidth=0.3, label=label)
        base += counts[key].to_numpy()
    ax1.set_ylim(0, 100)
    ax1.set_ylabel('Screened\nrecords (%)')
    ax1.legend(ncol=4, **legend_kw)

    # (2) best ternary technology, TEA (left, light) vs optimized (right, full colour)
    shift_mean, shift_sd = opti_shift_table(opti)
    TECHS = [('nanofiltration', 'Ternary NF'), ('extraction', 'Extraction'), ('none', V.FEASIBILITY_LABELS['infeasible'])]
    w = 0.36
    for offset, src, alpha in [(-w / 2 - 0.01, 'tea', 0.45), (w / 2 + 0.01, 'opt', 1.0)]:
        base = np.zeros(n)
        for t, label in TECHS:
            vals = shift_mean.loc[opti_pairs, f'{src}_{t}'].to_numpy()
            ax2.bar(x + offset, vals, bottom=base, width=w, color=V.TECH_COLORS[t], edgecolor='w', linewidth=0.3,
                    alpha=alpha)
            base += vals
        nf, nf_sd = shift_mean.loc[opti_pairs, f'{src}_nanofiltration'], shift_sd.loc[opti_pairs, f'{src}_nanofiltration']
        for xi, v, sd in zip(x + offset, nf, nf_sd):
            ax2.text(xi, 2, f'{v:.0f}±{sd:.0f}', rotation=90, va='bottom', ha='center', fontsize=FS, color='w')
    ax2.set_ylim(0, 100)
    ax2.set_ylabel('Best ternary\ntechnology (%)')
    tech_handles = [mpl.patches.Patch(color=V.TECH_COLORS[t], label=label) for t, label in TECHS]
    tech_handles += [mpl.patches.Patch(color='0.4', alpha=0.45, label='TEA (left bar)'),
                     mpl.patches.Patch(color='0.4', label='Optimized (right bar)')]
    # bottom-row legends below the pair labels (nothing between the panel rows)
    below_kw = {**legend_kw, 'loc': 'upper left', 'bbox_to_anchor': (-0.01, 0)}
    below = lambda ax: ax.transAxes + mpl.transforms.ScaledTranslation(0, -2.3 / 2.54, fig.dpi_scale_trans)
    ax2.legend(handles=tech_handles, ncol=3, bbox_transform=below(ax2), **below_kw)

    # (3) NF route energy: optimized vs TEA design (optimal records)
    ok = opti[opti['opt_status'] == 'optimal']
    data = [100 * ok.loc[ok['pair'] == p, 'cmp_opt_nf_vs_tea_nf_reduction'].dropna() for p in opti_pairs]
    ax3.boxplot(data, positions=x, widths=0.5, showfliers=False, medianprops=dict(color='k', lw=0.8),
                boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5), zorder=2)
    for i, (p, d) in enumerate(zip(opti_pairs, data)):
        ax3.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), d, s=2, color=pair_colors[p],
                    alpha=0.5, edgecolors='none', zorder=1, rasterized=True)
    ax3.set_ylim(-3, 103)
    ax3.set_ylabel('NF energy reduction\nvs TEA design (%)')

    # (4) mean energy reduction vs extraction, TEA vs optimized
    for i, pid in enumerate(opti_pairs):
        m, sd = shift_mean.loc[pid], shift_sd.loc[pid]
        ax4.plot([i - 0.12, i + 0.12], [m.e_tea, m.e_opt], color='0.6', lw=0.8, zorder=1)
        ax4.errorbar(i - 0.12, m.e_tea, yerr=sd.e_tea, fmt='o', ms=3, color='0.4', elinewidth=0.5, capsize=1)
        ax4.errorbar(i + 0.12, m.e_opt, yerr=sd.e_opt, fmt='D', ms=3, color=pair_colors[pid], elinewidth=0.5, capsize=1)
        print(f'{pid:22s} optimal {counts.loc[pid].get("optimal", 0):.1f} % | NF best: TEA '
              f'{V.pm(m.tea_nanofiltration, sd.tea_nanofiltration)} % -> opt {V.pm(m.opt_nanofiltration, sd.opt_nanofiltration)} % | '
              f'energy reduction: TEA {V.pm(m.e_tea, sd.e_tea)} % -> opt {V.pm(m.e_opt, sd.e_opt)} %')
    ax4.set_ylabel('Mean energy\nreduction (%)')
    ax4.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3, color='0.4', label='TEA (left)'),
                        Line2D([], [], ls='none', marker='D', ms=3, color='k', label='Optimized (right)')],
               ncol=2, bbox_transform=below(ax4), **below_kw)

    ax1.set_xticks(x, labels=[V.pair_label_from_id(p).replace(' / ', ' /\n') for p in opti_pairs])   # two lines
    ax1.set_xlim(-0.5, n - 0.5)
    for ax in (ax1, ax3):
        ax.tick_params(axis='x', labelbottom=False)
    for ax in (ax2, ax4):
        ax.tick_params(axis='x', labelrotation=90)
    for ax in axes:
        ax.tick_params(labelsize=FS)
        ax.yaxis.label.set_size(FS)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_optimization/opti_overview', dpi=600, svg_dpi=600, bbox_inches='tight')
    plt.close(fig)


# API-P scaffold classes (SMARTS as in appdata_figures_extra.extra_apis / main_apis)
API_CLASS_PAIRS = [('fda', 'retro'), ('fda', 'fda_i'), ('fda', 'genotoxic'), ('fda', 'catalyst')]
API_CLASS_STYLE = {'retro': dict(marker='D', color=V.OKABE_ITO['blue']), 'fda_i': dict(marker='^', color=V.OKABE_ITO['orange']),
                   'genotoxic': dict(marker='v', color=V.OKABE_ITO['vermillion']),
                   'catalyst': dict(marker='p', color=V.OKABE_ITO['sky_blue'])}


def api_class_statistics():
    '''
    Replicate statistics of the API-P separations per API-P structure class (V.API_CLASSES, one class per API; all
    solvents pooled), n_pairs = distinct solute pairs. Cached next to the impurity classes.
    '''
    path = f'{V.STAT_DIR}api_class_statistics{TEA_SUFFIX}.csv'
    if V.cache_is_current(path, TEA_SUFFIX):
        cached = pd.read_csv(path)
        if set(cached['dset2']) == {d2 for _, d2 in API_CLASS_PAIRS} and set(cached['api_class']) <= set(V.API_CLASSES):
            # rebuilt when the pair list or the class definitions change
            return cached
    pids = [V.pair_id(*dp) for dp in API_CLASS_PAIRS]
    df = V.load_all(TEA_SUFFIX)
    df = df[df['pair'].isin(pids)]
    classes = {smi: V.api_class(smi) for smi in df['solute_smiles_1'].unique()}   # one class per API (V.API_CLASSES)
    df = df.assign(api_class=df['solute_smiles_1'].map(classes)).dropna(subset=['api_class'])
    keys = ['dset2', 'api_class']
    tab = V.replicate_table(df, keys)
    n_pairs = df.drop_duplicates(keys + ['solute_smiles_1', 'solute_smiles_2']).groupby(keys).size().rename('n_pairs')
    tab = tab.merge(n_pairs.reset_index(), on=keys)
    tab.to_csv(path, index=False)
    return tab


# Organocatalyst classes merged / dropped for plotting only (TEA and class_statistics unchanged)
CATALYST_PLOT_CLASSES = {
    'Urea': '(Thio)urea', 'Thiourea': '(Thio)urea',
    'Squaramide': '(Thio)squaramide', 'Thiosquaramide': '(Thio)squaramide',
    'Secondary amine': 'Amine (2°/3°)', 'Cyclic sec. amine': 'Amine (2°/3°)', 'Tertiary amine': 'Amine (2°/3°)',
    'Aryl phosphoric acid': 'Chiral phosphoric acid', 'BINOL': 'Chiral phosphoric acid',
    'Cinchona (quinidine)': 'Cinchona', 'Proline': 'Proline', 'Imidazole': 'Imidazole', 'Amino acid': 'Amino acid',
}   # not listed (dropped): Other (Mannich), Sulfonamide, Ammonium betaine, Phosphoric acid (other), Unlabelled


def catalyst_plot_statistics():
    '''
    Replicate statistics of the X / Organocatalysts pairs per merged plotting class (CATALYST_PLOT_CLASSES; each catalyst
    carries one label, so no record counts twice), n_pairs = distinct solute pairs. Cached.
    '''
    path = f'{V.STAT_DIR}catalyst_plot_class_statistics{TEA_SUFFIX}.csv'
    if V.cache_is_current(path, TEA_SUFFIX):
        cached = pd.read_csv(path)
        if set(cached['impurity_label']) == set(CATALYST_PLOT_CLASSES.values()):   # rebuilt when the merge changes
            return cached
    df = V.load_all(TEA_SUFFIX)
    df = V.impurity_classes(df[df['dset2'] == 'catalyst'])
    df = df.assign(impurity_label=df['impurity_label'].map(CATALYST_PLOT_CLASSES)).dropna(subset=['impurity_label'])
    keys = ['dset2', 'dset1', 'impurity_label']
    tab = V.replicate_table(df, keys)
    n_pairs = df.drop_duplicates(keys + ['solute_smiles_1', 'solute_smiles_2']).groupby(keys).size().rename('n_pairs')
    tab = tab.merge(n_pairs.reset_index(), on=keys)
    tab.to_csv(path, index=False)
    return tab


CLASS_AREA_W_CM, CLASS_AREA_H_CM = 9, 4   # class_energy_reduction: total drawing-area width (3 panels) and height


@V.figure('main_classes_energy', 'Impurity and API scaffold classes: mean energy reduction (dot-and-whisker, from SI P)')
def main_classes_energy():
    '''
    Mean energy reduction per class (dot-and-whisker; replicate SD as whisker; both feasible; all solvents).
    Genotoxins and organocatalysts: same selection as SI P (classes with >= MIN_CLASS_PAIRS solute pairs for API-P or
    Synthetic-P); a genotoxin class is one row with known (filled) and alert (hollow) markers. Third panel: API-P /
    API-R and API-P / API-I per API-P scaffold class (classes with >= MIN_PAIRS solute pairs). A point is only drawn
    with >= MIN_PAIRS solute pairs.
    '''
    CLASS_TAB = V.class_statistics(TEA_SUFFIX)
    groups = ['genotoxic', 'catalyst']
    tabs = []
    for dset2 in groups:
        # organocatalysts: merged plotting classes (CATALYST_PLOT_CLASSES)
        # organocatalysts: merged plotting classes (CATALYST_PLOT_CLASSES)
        tab = CLASS_TAB[CLASS_TAB['dset2'] == dset2] if dset2 == 'genotoxic' else catalyst_plot_statistics()
        n = tab.pivot(index='impurity_label', columns='dset1', values='n_pairs')
        keep = n.index[n.max(axis=1) >= MIN_CLASS_PAIRS]
        tabs.append(tab[tab['impurity_label'].isin(keep)])

    # API-P structure classes (V.API_CLASSES; API-P / API-R, -I, Genotoxins, Organocatalysts)
    atab = api_class_statistics()
    n = atab.pivot(index='api_class', columns='dset2', values='n_pairs')
    atab = atab[atab['api_class'].isin(n.index[n.max(axis=1) >= MIN_PAIRS])]
    for _, r in atab.sort_values(['dset2', 'avg_e_win'], ascending=[True, False]).iterrows():
        print(f"fda-{r.dset2:6s} {r.api_class:15s} n={r.n_pairs:5d} | E red {V.pm(r.avg_e_win, r.avg_e_win_sd)} %")

    # panel content: (title, table, class column, series = [(filter, style, filled, offset)], mean lines)
    MS, EKW = 3, dict(elinewidth=0.6, capsize=1)
    panels = []
    for dset2, tab in zip(groups, tabs):
        tab = tab.assign(cls=tab['impurity_label'].str.replace(r' \((known|alert)\)$', '', regex=True))
        variants = [('known', True), ('alert', False)] if dset2 == 'genotoxic' else [(None, True)]
        series = []
        for dset1, style in DSET1_STYLE.items():
            for match, filled in variants:
                sub = tab[(tab['dset1'] == dset1) & (tab['n_pairs'] >= MIN_PAIRS)]
                series.append((sub if match is None else sub[sub['genotoxin_match'] == match], style, filled))
        means = [(V.pair_id(d1, dset2), st['color']) for d1, st in DSET1_STYLE.items()]
        panels.append((f'X / {V.dset_label(dset2)}', tab, series, means))
    atab = atab.rename(columns={'api_class': 'cls'})
    series = [(atab[(atab['dset2'] == d2) & (atab['n_pairs'] >= MIN_PAIRS)], API_CLASS_STYLE[d2], True)
              for _, d2 in API_CLASS_PAIRS]
    panels.append(('API-P (class) / X', atab, series, [(V.pair_id(d1, d2), API_CLASS_STYLE[d2]['color'])
                                                          for d1, d2 in API_CLASS_PAIRS]))

    # manual cm layout: drawing area CLASS_AREA_W_CM wide in total (panels in proportion to their classes)
    orders = [list(tab.groupby('cls')['avg_e_win'].max().sort_values(ascending=False).index) for _, tab, _, _ in panels]
    orders = [[c for c in o if c != 'Other'] + [c for c in o if c == 'Other'] for o in orders]   # 'Other' last
    for o in orders:   # Hydrazide directly after Hydrazine
        if 'Hydrazide' in o and 'Hydrazine' in o:
            o.remove('Hydrazide')
            o.insert(o.index('Hydrazine') + 1, 'Hydrazide')
    n_cls = [len(o) for o in orders]
    gap, left, bottom, h = 0.25, 1.1, 3.0, CLASS_AREA_H_CM
    unit = (CLASS_AREA_W_CM - gap * (len(panels) - 1)) / sum(n_cls)
    W, H = left + CLASS_AREA_W_CM + 0.2, bottom + h + 1.6
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    axes, x0 = [], left
    for k in n_cls:
        axes.append(fig.add_axes([x0 / W, bottom / H, k * unit / W, h / H], sharey=axes[0] if axes else None))
        x0 += k * unit + gap
    for ax, (title, tab, series, means), order in zip(axes, panels, orders):
        x = {c: i for i, c in enumerate(order)}
        for i in range(0, len(order), 2):   # alternating class bands
            ax.axvspan(i - 0.5, i + 0.5, color='0.93', lw=0, zorder=0)
        n_s = len(series)
        for k, (sub, style, filled) in enumerate(series):
            off = (k - (n_s - 1) / 2) * min(0.18, 0.7 / n_s)
            ax.errorbar(sub['cls'].map(x) + off, sub['avg_e_win'], yerr=sub['avg_e_win_sd'], fmt=style['marker'], ms=MS,
                        color=style['color'], mfc=style['color'] if filled else 'w', mew=0.7, ls='none', **EKW)
        for pid, color in means:
            ax.axhline(V.stat_lookup(pair_stats(), pid, 'avg_e_win')[0], color=color, ls='--', lw=0.5, zorder=1)
        ax.set_xticks(range(len(order)), labels=order, rotation=90)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_title(title, fontsize=6, loc='left', pad=2)
        if ax is not axes[0]:
            ax.tick_params(axis='y', labelleft=False)
    axes[0].set_ylabel('Mean energy reduction (%)')

    # one legend above: product sets and match basis | API-P separations (rows filled left to right)
    H_ = lambda st, label, filled=True: Line2D([], [], ls='none', marker=st['marker'], ms=MS, color=st['color'],
                                              mfc=st['color'] if filled else 'w', mew=0.7, label=label)
    row1 = [H_(st, V.dset_label(d)) for d, st in DSET1_STYLE.items()]
    row1 += [H_(dict(marker='o', color='k'), 'Known'), H_(dict(marker='o', color='k'), 'Alert', False)]
    row2 = [H_(API_CLASS_STYLE[d2], V.dset_label(d2)) for _, d2 in API_CLASS_PAIRS]
    handles = [h_ for pair in zip(row1, row2) for h_ in pair]   # column-wise fill -> two rows
    fig.legend(handles=handles, fontsize=6, frameon=False, ncol=4, loc='lower left',
               bbox_to_anchor=(left / W, (bottom + h + 0.4) / H), handletextpad=0.2, columnspacing=0.8, labelspacing=0.2)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_chemical_categories/class_energy_reduction', bbox_inches='tight')
    plt.close(fig)

    for _, r in pd.concat(tabs).sort_values(['dset2', 'dset1', 'avg_e_win'], ascending=[True, True, False]).iterrows():
        print(f"{r.dset1}-{r.dset2:9s} {r.impurity_label:26s} n={r.n_pairs:5d} | E red {V.pm(r.avg_e_win, r.avg_e_win_sd)} % | "
              f"ternary NF {V.pm(r.ternary_cnf, r.ternary_cnf_sd)} % | solvent red {V.pm(r.avg_solvent_reduction, r.avg_solvent_reduction_sd)} %")


@V.figure('main_classes_bubble', 'Impurity classes: bubble chart')
def main_classes_bubble():
    '''Impurity classes: bubble chart [notebook cell 28]'''
    CLASS_TAB = V.class_statistics(TEA_SUFFIX)
    # --- C2: ternary NF share vs energy reduction per class --------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14 / 2.54, 6 / 2.54), sharex=True, sharey=True)
    for ax, dset2 in zip(axes, ['genotoxic', 'catalyst']):
        tab = CLASS_TAB[(CLASS_TAB['dset2'] == dset2) & (CLASS_TAB['n_pairs'] >= MIN_PAIRS)]
        for dset1, style in DSET1_STYLE.items():
            sub = tab[tab['dset1'] == dset1]
            ax.errorbar(sub['ternary_cnf'], sub['avg_e_win'], xerr=sub['ternary_cnf_sd'], yerr=sub['avg_e_win_sd'],
                        fmt='none', ecolor='0.5', elinewidth=0.4, zorder=1)
            ax.scatter(sub['ternary_cnf'], sub['avg_e_win'], s=4 * np.sqrt(sub['n_pairs']), marker=style['marker'],
                       color=style['color'], alpha=0.7, edgecolors='k', linewidths=0.3, zorder=2, label=V.dset_label(dset1))
            for _, r in sub.iterrows():
                ax.annotate(r.impurity_label, (r.ternary_cnf, r.avg_e_win), fontsize=4, xytext=(2, 2), textcoords='offset points')
        ax.set_xlabel('Ternary NF share (%)')
        ax.set_title(f'X / {V.dset_label(dset2)}', fontsize=6)
    axes[0].set_ylabel('Mean energy reduction (%)')
    axes[0].legend(fontsize=5, frameon=False, markerscale=0.6)
    plt.tight_layout()
    V.savefig(fig, f'{V.FIG_DIR}main_plot_chemical_categories/class_bubble')
    plt.close(fig)


# Main robustness figure: API-P, Synthetic-P and Naturals separations, without the genotoxin pairs (all: SI J)
ROBUSTNESS_PAIRS = [dp for dp in V.DATASET_PAIRS if dp[0] in ('fda', 'uspto_p', 'coconut') and dp[1] != 'genotoxic']


@V.figure('main_robustness', 'Decision robustness under input uncertainty')
def main_robustness():
    '''Decision robustness under input uncertainty (per solvent: SI J) [notebook cell 30]'''
    import appdata_figures_si as S
    rob = S.robustness_records()  # at least one technology feasible
    pair_ids = [V.pair_id(*dp) for dp in ROBUSTNESS_PAIRS]
    rob = rob[rob['pair'].isin(pair_ids)]
    shares = S.robustness_shares(rob, pair_ids)
    print(shares.round(1))
    tot = rob['decision'].value_counts(normalize=True).mul(100).round(1)
    print('All pairs and solvents:', tot.to_dict())

    fig, ax = plt.subplots(figsize=(8 / 2.54, 6 / 2.54))
    S.robustness_bars(ax, shares)
    ax.set_xlabel('Solute pairs × solvents, ≥ 1 feasible (%)')
    plt.tight_layout()
    # legend at a fixed distance below the axes (below the x label), independent of the axes height
    ax.legend(fontsize=5, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.3, 0),
              bbox_transform=ax.transAxes + mpl.transforms.ScaledTranslation(0, -0.75 / 2.54, fig.dpi_scale_trans))
    # drawing-area height scaled to the number of pairs (6 cm figure with all 14 pairs as reference)
    V.set_axes_height(fig, ax.get_position().height * 6 * len(pair_ids) / len(V.DATASET_PAIRS))
    p = ax.get_position()
    ax.set_position([p.x0, p.y0, 0.8 * p.width, p.height])   # drawing area 20 % narrower (left edge kept)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_technology_selection/decision_robustness', bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Panels taken over from the SI (the SI figures are kept)
# ---------------------------------------------------------------------------------------------

RHO_TEA = 0.5             # solute error correlation used in the TEA (appdata_tea_input_generator.REJECTION_RHO)
MIN_CLASS_PAIRS = 30      # impurity classes shown in the main figure: >= this many solute pairs for API-P or Synthetic-P
ABATEMENT_TRIM = (2, 98)  # abatement-cost curve shown between these percentiles of the records (extreme tails cut)


@V.figure('main_ts_confidence', 'Membrane-selection confidence vs number of candidate membranes (from SI E, c)')
def main_ts_confidence():
    import glob
    files = sorted(f for f in glob.glob('results_appdata/membrane_selection_sensitivity/*.csv')
                   if not f.endswith('_summary.csv'))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    col = f'confidence_rho_{RHO_TEA:g}'
    ns = sorted(df['n_membranes'].unique())
    fig, ax = plt.subplots(figsize=(FIG2_CONF_WIDTH_CM / 2.54, 5.5 / 2.54))
    ax.boxplot([df.loc[df['n_membranes'] == n, col] for n in ns], positions=range(len(ns)), widths=0.6, whis=(5, 95),
               showfliers=False, patch_artist=True, medianprops=dict(color='k', lw=0.8),
               boxprops=dict(lw=0.5, facecolor=plt.get_cmap(V.SEQ_CMAP)(0.5)), whiskerprops=dict(lw=0.5),
               capprops=dict(lw=0.5))
    ax.plot(range(len(ns)), [1 / n for n in ns], 'k--', lw=0.6, label='1 / n (random)')
    ax.set_xticks(range(len(ns)), labels=[str(n) for n in ns])
    ax.set_xlabel('Candidate\nmembranes (–)')
    ax.set_ylabel('Selection confidence (–)')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=4.5, frameon=False, loc='upper right', handlelength=1.5, borderaxespad=0.2)
    for n in ns:
        print(f'{n} membranes: median confidence {df.loc[df["n_membranes"] == n, col].median():.2f} '
              f'({(df["n_membranes"] == n).sum()} pair-solvent records)')
    plt.tight_layout()
    V.set_axes_height(fig, FIG2_BOTTOM_AXES_CM)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_technology_selection/membrane_confidence')
    plt.close(fig)


ABATEMENT_CATS = [('winwin', 'Win–win', V.OKABE_ITO['bluish_green']), ('cost', 'At a cost', V.OKABE_ITO['vermillion']),
                  ('nosaving', 'Reference best', V.GREY)]
ABATEMENT_BASES = (('tac', -0.2, 1.0), ('opex', 0.2, 0.45))   # basis, bar offset, colour shade (1 = full colour)


def shade(c, f):
    '''Colour c blended with white (f = 1: c, f = 0: white).'''
    return mcolors.to_hex(f * np.array(mcolors.to_rgb(c)) + (1 - f) * np.ones(3))


def abatement_records():
    '''Abatement costs (all regions, OPEX and TAC basis) of the records where NF and extraction are both feasible.'''
    AC_COLS = [f'{r}_abatement_cost_{b}' for r in V.REGIONS for b in ('opex', 'tac')]
    ac_all = V.load_sustainability(TEA_SUFFIX, columns=AC_COLS, tea_columns=V.FEASIBILITY_COLUMNS)
    return ac_all[V.both_feasible(ac_all)]


def abatement_shares_panel(ax, ac):
    '''Outcome shares (win-win / at a cost / reference best) per region, TAC (dark) and OPEX (light) basis bars.'''
    x = np.arange(len(V.REGIONS))
    for k, (basis, w_off, f) in enumerate(ABATEMENT_BASES):
        bottom = np.zeros(len(V.REGIONS))
        for c, label, color in ABATEMENT_CATS:
            vals = []
            for r in V.REGIONS:
                v = ac[f'{r}_abatement_cost_{basis}']
                cat = np.select([v < 0, v >= 0], ['winwin', 'cost'], 'nosaving')
                vals.append(100 * pd.Series(cat == c).groupby(ac['sample_idx'].to_numpy()).mean().mean())
            ax.bar(x + w_off, vals, 0.38, bottom=bottom, color=shade(color, f), edgecolor='none')
            bottom += np.array(vals)
    ax.set_ylim(0, 100)


@V.figure('main_sus_reductions', 'OPEX, TAC and GWP reduction per region with the abatement outcome shares below (both feasible)')
def main_sus_reductions():
    '''
    Top: OPEX, TAC and GWP reduction per region (from SI N, a); bottom: abatement outcome shares (from SI N). Records
    where both technologies are feasible. Total drawing-area height (both panels) = SUS_ROW2_AREA_CM.
    '''
    red = V.sus_table('statistics_overall', TEA_SUFFIX)
    ac = abatement_records()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(SUS_BAR_WIDTH_CM / 2.54, 7 / 2.54), sharex=True)
    x, w = np.arange(len(V.REGIONS)), 0.26
    OI = V.OKABE_ITO
    for i, (k, color, label) in enumerate([('opex', OI['sky_blue'], 'OPEX'), ('tac', OI['blue'], 'TAC'),
                                           ('gwp_energy', OI['orange'], 'GWP')]):
        c = [f'{r}_{k}_reduction' for r in V.REGIONS]
        ax.bar(x + (i - 1) * w, red[c].iloc[0], w, yerr=red[[k_ + '_sd' for k_ in c]].iloc[0], color=color,
               edgecolor='none', error_kw=dict(elinewidth=0.5, capsize=1, capthick=0.5), label=label)
    ax.set_ylabel('Reduction (%)')
    ax.set_ylim(0, 70)
    ax.set_yticks([30, 60])   # no 0: would collide with the 100 of the panel below
    ax.legend(fontsize=6, frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=0.8,
              handletextpad=0.3, columnspacing=0.6, borderaxespad=0.1)

    abatement_shares_panel(ax2, ac)
    ax2.set_ylabel('Outcome (%)')
    ax2.set_yticks([0, 50, 100])
    ax2.set_xticks(x, labels=[V.REGION_LABELS[r] for r in V.REGIONS], rotation=45, ha='right', rotation_mode='anchor')
    fig.align_ylabels([ax, ax2])
    plt.tight_layout(pad=0.2, h_pad=0.3)
    V.stack_axes_heights(fig, [([ax], (SUS_ROW2_AREA_CM - 0.15) / 2), ([ax2], (SUS_ROW2_AREA_CM - 0.15) / 2)],
                         gap_cm=0.15)
    # outcome legend below the region labels: each category as a dark (TAC) | light (OPEX) patch pair
    from matplotlib.legend_handler import HandlerTuple
    handles = [tuple(Patch(facecolor=shade(color, f), edgecolor='none') for *_, f in ABATEMENT_BASES)
               for _, _, color in ABATEMENT_CATS]
    ax2.legend(handles, [label for _, label, _ in ABATEMENT_CATS], fontsize=6, frameon=False, ncol=1,
               loc='upper center', bbox_to_anchor=(0.4, 0),
               bbox_transform=ax2.transAxes + mpl.transforms.ScaledTranslation(0, -0.75 / 2.54, fig.dpi_scale_trans),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=2.4, labelspacing=0.2,
               title='Outcome: TAC (dark) | OPEX (light)', title_fontsize=6)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_sustainability/reductions_by_region', bbox_inches='tight')
    plt.close(fig)


# second row of the sustainability figure: drawing-area height shared by decarbonization (total of the 2 x 2),
# abatement_cost and reductions_by_region (65 % of the earlier 5.45 cm)
SUS_ROW2_AREA_CM = 0.65 * 5.45
MAIN_DECARB_KW = dict(width_cm=1.4 * 0.6 * 9, height_cm=7, nrows=2, ncols=2, title_fontsize=6, legend_ncol=2,
                      area_cm=SUS_ROW2_AREA_CM, inside_labels=True)


@V.figure('main_sus_decarbonization', 'GWP reduction under grid decarbonization (from SI N)')
def main_sus_decarbonization():
    import appdata_figures_si as S
    S.decarbonization_figure(f'{V.FIG_DIR}main_plot_sustainability/decarbonization', **MAIN_DECARB_KW)


ABATEMENT_AXES_WIDTH_CM = 1.2 * 3.75   # abatement-cost curve (outcome shares: under reductions_by_region)


@V.figure('main_sus_abatement', 'CO2 abatement cost curve (zoomed, tails cut), both feasible (from SI N)')
def main_sus_abatement():
    ac = abatement_records()
    fig, ax = plt.subplots(figsize=(9 / 2.54, 6.5 / 2.54))

    # median abatement-cost curve over replicates, records sorted, central percentiles only
    lo, hi = ABATEMENT_TRIM
    grid = np.linspace(lo, hi, 300)
    ymin, ymax = np.inf, -np.inf
    for r in V.REGIONS:
        for basis, ls in (('tac', '-'), ('opex', '--')):
            curves = [np.percentile(g[f'{r}_abatement_cost_{basis}'].dropna(), grid)
                      for _, g in ac.groupby('sample_idx') if g[f'{r}_abatement_cost_{basis}'].notna().any()]
            if curves:
                y = np.median(curves, axis=0)
                ymin, ymax = min(ymin, y.min()), max(ymax, y.max())
                ax.plot(grid, y, ls=ls, color=V.REGION_COLORS[r], lw=1,
                        label=V.REGION_LABELS[r] if basis == 'tac' else None)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_yscale('symlog', linthresh=100)
    ax.set_ylim(ymin * 1.3 if ymin < 0 else ymin, ymax * 1.3)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(f'Abating records, sorted ({lo}–{hi} %)')
    ax.set_ylabel('Abatement cost\n(USD t$^{-1}$ CO$_2$eq)')
    ax.plot([], [], 'k-', lw=1, label='TAC basis')
    ax.plot([], [], 'k--', lw=1, label='OPEX basis')
    ax.legend(fontsize=6, frameon=False, ncol=1, loc='upper left', handlelength=1.8, labelspacing=0.2, borderaxespad=0.2)

    plt.tight_layout(pad=0.2)
    # drawing area: height = SUS_ROW2_AREA_CM (decarbonization total), width 20 % above the earlier 3.75 cm panel
    W_cm, H_cm = (v * 2.54 for v in fig.get_size_inches())
    p = ax.get_position()
    left, right = p.x0 * W_cm, (1 - p.x1) * W_cm
    W_new = left + ABATEMENT_AXES_WIDTH_CM + right
    fig.set_size_inches(W_new / 2.54, H_cm / 2.54)
    ax.set_position([left / W_new, p.y0, ABATEMENT_AXES_WIDTH_CM / W_new, p.height])
    V.set_axes_height(fig, SUS_ROW2_AREA_CM)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_sustainability/abatement_cost', bbox_inches='tight')
    plt.close(fig)


