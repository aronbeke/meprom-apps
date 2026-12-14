'''
Supplementary-information figures.
Converted from the former appdata_vis_tea_si.ipynb; every figure is a registered function (appdata_figures.py runs them).
'''
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import UnivariateSpline
import seaborn as sns
import matplotlib.colors as mcolors
import math
import matplotlib.cm as cm
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
import model.appdata_vis
from matplotlib import colors as mcolors
from matplotlib import cm
import json
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import model.energetics as energetics
import model.sustainability as sus
import plotly.express as px
import appdata_vis_common as V

TEA_SUFFIX = V.TEA_SUFFIX  # set by appdata_figures.run

def pair_stats():
    '''Replicate statistics per pair (V.uncertainty_statistics, cached csv).'''
    return V.uncertainty_statistics(TEA_SUFFIX, 'combo')


def pair_solvent_stats():
    '''Replicate statistics per pair and solvent (V.uncertainty_statistics, cached csv).'''
    return V.uncertainty_statistics(TEA_SUFFIX, 'solvent_and_combo')


# TEA results to visualise: suffix written by appdata_tea.py from --cratio-0/--cratio-target
# ('_10_to_100' or '_10_to_1000'). Used for TEA, statistics and country files.

# Shared helpers (appdata_vis_common.py). ± = SD over the replicate datasets (parameter samples, sample_idx).
# Statistics are cached in results_appdata/tea_statistics/uncertainty_*.csv; REFRESH_STATS = True rebuilds them.
ERR = dict(elinewidth=0.5, capsize=1, capthick=0.5)

SIM_LEVELS = ['low', 'average', 'high']

def sim_level_stats(dset1, dset2, suffix, columns):
    '''
    Per (solvent, similarity level): mean and SD over replicates of 100 x mean(column) for every column, over the
    records where NF and extraction are both feasible. Columns 'only_nf' / 'only_ext': share of the only-NF /
    only-extraction feasible records among all valid records.
    '''
    df = V.load_all(suffix)
    df = df[df['pair'] == V.pair_id(dset1, dset2)]
    feas = V.feasibility_class(df)
    keys = ['solvent', 'similarity_level', 'sample_idx']
    share_cols = [c for c in columns if c in ('only_nf', 'only_ext')]
    other_cols = [c for c in columns if c not in share_cols]
    parts = []
    if share_cols:
        parts.append(100 * df.assign(only_nf=(feas == 'only_nf').astype(float), only_ext=(feas == 'only_ext').astype(float))
                     .groupby(keys)[share_cols].mean())
    if other_cols:
        both = df[(feas == 'both').to_numpy()]
        cat = V.tech_category(both)
        is_tern = cat.str.startswith('cnf')
        both = both.assign(ternary=is_tern.astype(float),
                           binary_or_ternary=(is_tern | cat.isin(['ext_cnf', 'ext_coupled'])).astype(float))
        parts.append(100 * both.groupby(keys)[other_cols].mean())
    rep = pd.concat(parts, axis=1)[list(columns)]
    return rep.groupby(level=[0, 1]).mean(), rep.groupby(level=[0, 1]).std(ddof=1)

def sim_level_tac(dset1, dset2, suffix):
    '''Per (solvent, similarity level): mean and SD over replicates of the TAC reduction [%] of every region
    (sustainability layer), over the records where NF and extraction are both feasible.'''
    cols = [f'{r}_tac_reduction' for r in V.REGIONS]
    df = V.load_sustainability(suffix, pairs=[(dset1, dset2)], columns=cols,
                               tea_columns=['similarity_level'] + V.FEASIBILITY_COLUMNS)
    df = df[V.both_feasible(df)]
    rep = 100 * df.groupby(['solvent', 'similarity_level', 'sample_idx'])[cols].mean()
    return rep.groupby(level=[0, 1]).mean(), rep.groupby(level=[0, 1]).std(ddof=1)


def country_bars(dset1, dset2, suffix, kind, out_path):
    # kind: 'gwp' or 'cost'; one panel per country, bars per solvent and similarity level, ± SD over replicates.
    # kind 'cost': filled bars = OPEX reduction (TEA), outlined bars = TAC reduction (sustainability layer).
    # Records where NF and extraction are both feasible.
    solvents = V.SOLVENTS
    cols = [f'{c}_{kind}_reduction' for c in ['USA', 'CHN', 'IND', 'EUR']]
    titles = V.REGION_LABELS
    name = 'GWP' if kind == 'gwp' else 'OPEX'
    with_tac = kind == 'cost'
    mean, sd = sim_level_stats(dset1, dset2, suffix, cols)
    if with_tac:
        tac_mean, tac_sd = sim_level_tac(dset1, dset2, suffix)
    fig, axes = plt.subplots(4, 1, figsize=(18 / 2.45, 18 / 2.45), sharex=True)
    bar_width, gap_between_groups = 0.2, 0.15
    bw = bar_width / 2 if with_tac else bar_width
    group_starts = np.arange(len(solvents)) * (len(SIM_LEVELS) * bar_width + gap_between_groups)
    for ax, col in zip(axes, cols):
        region = col[:3]
        for i, solvent in enumerate(solvents):
            for j, lvl in enumerate(SIM_LEVELS):
                if (solvent, lvl) not in mean.index:
                    continue
                x = group_starts[i] + j * bar_width
                ax.bar(x - (bw / 2 if with_tac else 0), mean.loc[(solvent, lvl), col], yerr=sd.loc[(solvent, lvl), col],
                       width=bw, color=V.SIMILARITY_COLORS[lvl], edgecolor='black', lw=0.4, error_kw=ERR,
                       label=lvl if i == 0 else "")
                if with_tac and (solvent, lvl) in tac_mean.index:
                    tcol = f'{region}_tac_reduction'
                    ax.bar(x + bw / 2, tac_mean.loc[(solvent, lvl), tcol], yerr=tac_sd.loc[(solvent, lvl), tcol],
                           width=bw * 0.85, facecolor='none', edgecolor=V.SIMILARITY_COLORS[lvl], lw=1.4, error_kw=ERR)
        ax.set_ylabel("Reduction (%)" if with_tac else f"{name} reduction (%)")
        ax.set_title(f"{titles[region]} {name}{' and TAC' if with_tac else ''} reduction (both feasible)")
        ax.set_ylim(0, 100)
        handles, labels = ax.get_legend_handles_labels()
        if with_tac:
            handles += [Patch(facecolor=V.GREY, edgecolor='k', lw=0.4, label='OPEX'),
                        Patch(facecolor='none', edgecolor='k', lw=1.4, label='TAC')]
            labels += ['OPEX', 'TAC']
        ax.legend(handles, labels, ncol=5, fontsize=5)
    axes[-1].set_xticks(group_starts + (len(SIM_LEVELS) - 1) * bar_width / 2)
    axes[-1].set_xticklabels(solvents, rotation=45, ha='right')
    plt.tight_layout()
    V.savefig(fig, out_path)
    plt.close(fig)


@V.figure('si_e_frontiers', 'PLOT E: rejection selectivity vs similarity, quantile frontiers per solvent (all pairs)')
def si_a_1():
    '''PLOT E: rejection selectivity frontiers (pooled) [notebook cell 3]'''
    mpl.rcParams['svg.fonttype'] = 'none'

    FRONTIER_QUANTILE = 0.95
    N_BINS = 30
    SMOOTHING = True

    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]

    solvent = 'Acetonitrile'

    dfs = []
    for i in range(len(dataset_pairs)):
        dset1, dset2 = dataset_pairs[i]
        # Load CSV for given solvent and dataset pair
        df = V.read_tea(f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv')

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
        dfs.append(df)

    # Prepare plotting
    color_map = dict(V.SIMILARITY_COLORS)

    plt.rcParams.update({"font.size": 6})
    fig, axes = plt.subplots(4, 4, figsize=(18 / 2.45, 18 / 2.45), sharex= True, sharey=True)
    axes = axes.flatten()  # Easier indexing for 3x3 layout

    for idx in range(len(dataset_pairs)):
        ax = axes[idx]
        dset1, dset2 = dataset_pairs[idx]

        # Extract data for this solvent
        df = dfs[idx]
        x = df['similarity']
        y = df['rejection_selectivity']
        colors = df['similarity_level'].map(color_map)

        # Scatter plot with color mapping (optional: map color to similarity)
        x_np = df['similarity'].to_numpy()
        y_np = df['rejection_selectivity'].to_numpy()

        mask = np.isfinite(x_np) & np.isfinite(y_np)
        x_np = x_np[mask]
        y_np = y_np[mask]

        # Bin in x
        bins = np.linspace(x_np.min(), x_np.max(), N_BINS + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])

        y_q = []

        for i in range(N_BINS):
            in_bin = (x_np >= bins[i]) & (x_np < bins[i + 1])
            if np.sum(in_bin) >= 5:  # avoid empty / noisy bins
                y_q.append(np.quantile(y_np[in_bin], FRONTIER_QUANTILE))
            else:
                y_q.append(np.nan)

        y_q = np.array(y_q)

        # Remove empty bins
        valid = np.isfinite(y_q)
        x_front = bin_centers[valid]
        y_front = y_q[valid]

        # Optional smoothing
        if SMOOTHING and len(x_front) > 5:
            spline = UnivariateSpline(x_front, y_front, s=0.5 * len(x_front))
            y_front = spline(x_front)

        # Plot frontier
        ax.plot(
            x_front,
            y_front,
            color='black',
            linewidth=1.2,
            zorder=3
        )

        ax.scatter(
            x_np, y_np,
            c=colors,
            s=5,
            alpha=0.4,
            edgecolor='none',
            zorder=1,
            rasterized=True  # ~10^5 points: embedded as an image in the SVG (axes, text, frontiers stay vector)
        )

        ax.set_title(V.pair_label(dset1, dset2), fontsize=6)
        ax.set_xlabel('Similarity (–)', fontsize=6)
        ax.set_ylabel('log10(Rejection Selectivity) (–)', fontsize=6)
        ax.tick_params(axis='both', which='major', labelsize=6)

    # Create a legend for similarity levels in the next unused subplot
    legend_ax = axes[len(dataset_pairs)]
    legend_ax.axis('off')  # Hide the axes
    # add legend elements
    legend_elements = [
        mpl.lines.Line2D([0], [0], marker='o', color='w', label='High Similarity',
                         markerfacecolor=color_map['high'], markersize=6, markeredgecolor='k', markeredgewidth=0.2),
        mpl.lines.Line2D([0], [0], marker='o', color='w', label='Average Similarity',
                         markerfacecolor=color_map['average'], markersize=6, markeredgecolor='k', markeredgewidth=0.2),
        mpl.lines.Line2D([0], [0], marker='o', color='w', label='Low Similarity',
                         markerfacecolor=color_map['low'], markersize=6, markeredgecolor='k', markeredgewidth=0.2)
    ]
    legend_ax.legend(handles=legend_elements, loc='center', fontsize=6)

    # Remove unused subplots
    for ax in axes[len(dataset_pairs)+1:]:
        ax.remove()

    # Adjust layout
    plt.tight_layout()

    # Ensure output directory exists
    # Save as PNG and SVG
    out_path = V.si_path('e', f'{solvent}_all_pairs_qr_frontier')
    plt.savefig(f'{out_path}.png', dpi=400)
    plt.savefig(f'{out_path}.svg', dpi=400)  # resolution of the rasterized point / density layers

    plt.close(fig)


@V.figure('si_e_frontiers_combined', 'PLOT E: rejection selectivity vs similarity, frontiers of all solvents combined with KDE contours')
def si_a_2():
    '''PLOT E: rejection selectivity frontiers per solvent with KDE contours [notebook cell 4]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    sns.set_style("white")

    FRONTIER_QUANTILE = 0.95
    N_BINS = 30
    SMOOTHING = False
    KDE_MAX_POINTS = 20000  # points used for the KDE contours per solvent

    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]

    solvents = [
        'Acetone', 'Acetonitrile', 'Ethanol', 'Methanol',
        'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran',
        'Toluene', 'Water'
    ]

    solvent_colors = dict(V.SOLVENT_COLORS)


    contour_colors = {
        solvent: mcolors.to_rgba(color, alpha=0.6)
        for solvent, color in solvent_colors.items()
    }

    color_all = V.OKABE_ITO['black']

    plt.rcParams.update({"font.size": 6})
    fig, axes = plt.subplots(3, 3, figsize=(18 / 2.45, 18 / 2.45), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, solvent in zip(axes, solvents):

        dfs = []

        # --- Load and concatenate all dataset pairs for this solvent ---
        for dset1, dset2 in dataset_pairs:
            path = f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv'
            if not os.path.exists(path):
                continue

            df = V.read_tea(path)
            df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1)]

            REJSEL1 = (1 - df['solute_rejection_1']) / (1 - df['solute_rejection_2'])
            REJSEL2 = (1 - df['solute_rejection_2']) / (1 - df['solute_rejection_1'])
            df['rejection_selectivity'] = np.log10(np.maximum(REJSEL1, REJSEL2))

            dfs.append(df)

        if len(dfs) == 0:
            ax.set_visible(False)
            continue

        df_all = pd.concat(dfs, ignore_index=True)

        x_np = df_all['similarity'].to_numpy()
        y_np = df_all['rejection_selectivity'].to_numpy()

        mask = np.isfinite(x_np) & np.isfinite(y_np)
        x_np = x_np[mask]
        y_np = y_np[mask]

        # --- Background ---
        ax.scatter(
            x_np, y_np,
            c="#cececeff",
            s=3,
            alpha=1.00,
            edgecolor='none',
            zorder=1,
            rasterized=True  # embedded as an image in the SVG (axes, text, frontiers stay vector)
        )

        # --- KDE background (seaborn), fitted on a random subsample (speed; replicates x5 the rows) ---
        kde_idx = np.random.default_rng(0).choice(len(x_np), min(KDE_MAX_POINTS, len(x_np)), replace=False)
        x_kde, y_kde = x_np[kde_idx], y_np[kde_idx]
        if len(x_np) > 50:  # avoid degenerate KDEs
            sns.kdeplot(
                x=x_kde,
                y=y_kde,
                ax=ax,
                fill=True,
                levels=20,
                thresh=0.02,
                cmap=sns.light_palette(solvent_colors[solvent], as_cmap=True),
                alpha=0.5,
                zorder=2,
                rasterized=True
            )

            sns.kdeplot(
                x=x_kde,
                y=y_kde,
                ax=ax,
                fill=False,
                levels=20,
                thresh=0.02,
                color=contour_colors[solvent],  # all contours same color
                linewidths=0.4,
                zorder=3,
                rasterized=True
            )

        # --- Binned quantile frontier ---
        bins = np.linspace(x_np.min(), x_np.max(), N_BINS + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        y_q = []

        for i in range(N_BINS):
            in_bin = (x_np >= bins[i]) & (x_np < bins[i + 1])
            if np.sum(in_bin) >= 5:
                y_q.append(np.quantile(y_np[in_bin], FRONTIER_QUANTILE))
            else:
                y_q.append(np.nan)

        y_q = np.array(y_q)
        valid = np.isfinite(y_q)

        x_front = bin_centers[valid]
        y_front = y_q[valid]

        if SMOOTHING and len(x_front) > 5:
            spline = UnivariateSpline(x_front, y_front, s=0.5 * len(x_front))
            y_front = spline(x_front)

        ax.plot(
            x_front,
            y_front,
            color='black',
            linewidth=1.4,
            zorder=4
        )

        ax.set_title(solvent, fontsize=7)
        ax.set_xlabel('Similarity (–)', fontsize=6)
        ax.set_ylabel('log10(Rejection Selectivity) (–)', fontsize=6)
        ax.tick_params(axis='both', which='major', labelsize=6)
        ax.set_ylim(-0.05, 3.05)
        ax.set_xlim(0.0, 1.0)

    # --- Legend (single, global) ---
    # legend_elements = [
    #     mpl.lines.Line2D([0], [0], marker='o', color='w', label='High Similarity',
    #                      markerfacecolor=color_map['high'], markersize=6),
    #     mpl.lines.Line2D([0], [0], marker='o', color='w', label='Average Similarity',
    #                      markerfacecolor=color_map['average'], markersize=6),
    #     mpl.lines.Line2D([0], [0], marker='o', color='w', label='Low Similarity',
    #                      markerfacecolor=color_map['low'], markersize=6)
    # ]

    # fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=6)

    # plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.tight_layout()

    # --- Save ---
    out_path = V.si_path('e', 'all_solvents_combined_frontier')
    plt.savefig(f'{out_path}.png', dpi=400)
    plt.savefig(f'{out_path}.svg', dpi=400)  # resolution of the rasterized point / density layers

    plt.close(fig)


@V.figure('si_c', 'PLOT C: best-membrane frequency per solvent, per dataset pair')
def si_b():
    '''PLOT C: per pair [notebook cell 6]'''
    solvents = V.SOLVENTS
    mem_all = V.load_all(TEA_SUFFIX, columns=['sample_idx', 'membrane'])

    def ternary_plot_b(dset1, dset2):
        df = mem_all[mem_all['pair'] == V.pair_id(dset1, dset2)]
        shares = (df.groupby(['solvent', 'sample_idx'])['membrane'].value_counts(normalize=True).mul(100)
                    .unstack(fill_value=0))
        mean, sd = shares.groupby(level='solvent').mean(), shares.groupby(level='solvent').std(ddof=1)
        ymax = (mean + sd.fillna(0)).to_numpy().max()

        fig, axes = plt.subplots(3, 3, figsize=(18 / 2.45, 18 / 2.45))
        axes = axes.flatten()
        for idx, sol in enumerate(solvents):
            ax = axes[idx]
            if sol not in mean.index:
                ax.set_visible(False)
                continue
            m = mean.loc[sol][mean.loc[sol] > 0].sort_values(ascending=False)
            ax.bar(m.index, m.values, yerr=sd.loc[sol, m.index].values, color=V.TECH_COLORS['nanofiltration'], edgecolor='k', error_kw=ERR)
            ax.set_title(sol, fontsize=6)
            ax.set_ylabel('Frequency (%)', fontsize=6)
            ax.set_xlabel('Membrane', fontsize=6)
            ax.tick_params(axis='x', rotation=90, labelsize=5)
            ax.tick_params(axis='y', labelsize=5)
            ax.set_ylim(0, ymax * 1.05)
        plt.tight_layout()
        V.savefig(fig, V.si_path('c', f'{dset1}_{dset2}'))
        plt.close(fig)

    for dset1, dset2 in V.DATASET_PAIRS:
        ternary_plot_b(dset1, dset2)


@V.figure('si_f', 'PLOT F: technology frequencies and energy reduction vs similarity, per dataset pair')
def si_c():
    '''PLOT F: per pair and solvent [notebook cell 8]'''
    mpl.rcParams['svg.fonttype'] = 'none'

    PLOT_C_COLUMNS = ['sample_idx', 'solvent', 'similarity', 'solute_solubility_1', 'solute_solubility_2',
                      'solute_extractor_solubility_1', 'solute_extractor_solubility_2', 'solute_rejection_1',
                      'solute_rejection_2', 'energy_reduction', 'ext_evap_energy', 'nf_coupled_energy', 'best_ternary',
                      'best_configuration', 'nf_coupled_recovery',
                      'nf_coupled_total_area', 'nf_evap_no_stages', 'nf_coupled_no_stages', 'ext_coupled_recovery',
                      'ext_coupled_total_area', 'ext_coupled_no_stages']

    def ternary_plot_c(dset1, dset2, suffix):
        ### DATA AND STATISTICS ###

        combo_sum_df = pd.read_csv(f'results_appdata/tea_statistics/statistics_by_combo{suffix}.csv')
        solv_sum_df = pd.read_csv(f'results_appdata/tea_statistics/statistics_by_solvent_and_combo{suffix}.csv')
        # all solvents of the pair (former results_appdata/tea_aggregated file), only the needed columns
        file_df = V.load_pair(dset1, dset2, suffix, columns=PLOT_C_COLUMNS)
        # pie (panel a): configuration counts of every feasibility class (all valid records of the pair)
        feas_all, cat_all = V.feasibility_class(file_df), V.tech_category(file_df)
        cfg_counts = lambda cls, tech: [int(((feas_all == cls) & (cat_all == f'{tech}_{k}')).sum())
                                        for k in ('cnf', 'eva', 'coupled', 'non')]
        pie_counts = {'both_nf': cfg_counts('both', 'cnf'), 'both_ext': cfg_counts('both', 'ext'),
                      'only_nf': cfg_counts('only_nf', 'cnf'), 'only_ext': cfg_counts('only_ext', 'ext'),
                      'infeasible': [int((feas_all == 'infeasible').sum())]}
        # technology comparison (reductions, recoveries, decision boundary, scatter): records where NF and
        # extraction are both feasible; the feasibility-class shares are shown in the pie (panel a)
        file_df = file_df[V.both_feasible(file_df)].reset_index(drop=True)

        file_df['logPhi1'] = np.log10(file_df['solute_extractor_solubility_1']/file_df['solute_solubility_1'])
        file_df['logPhi2'] = np.log10(file_df['solute_extractor_solubility_2']/file_df['solute_solubility_2'])

        filtered_df = file_df[(file_df['solute_rejection_1']<1) & (file_df['solute_rejection_2']<1)]
        filtered_df.reset_index()
        length = len(filtered_df)
        DLOGP = abs(np.array(filtered_df['logPhi1']) - np.array(filtered_df['logPhi2']))
        REJSEL1 = np.array([np.divide((1 - np.array(filtered_df['solute_rejection_1'])),(1 - np.array(filtered_df['solute_rejection_2'])))])
        REJSEL2 = np.array([np.divide((1 - np.array(filtered_df['solute_rejection_2'])),(1 - np.array(filtered_df['solute_rejection_1'])))])
        REJSELS = np.transpose(np.concatenate((REJSEL1,REJSEL2),axis=0))
        REJSEL = np.log10(np.max(REJSELS,axis=1))

        filtered = {
            'dlogphi' : DLOGP,
            'rejsel' : REJSEL,
            'length' : length
        }

        E_WIN_FILTERED = np.array(filtered_df['energy_reduction'])
        for i in range(length):
            if E_WIN_FILTERED[i] < 0:
                E_WIN_FILTERED[i] = 0
            if math.isnan(E_WIN_FILTERED[i]) and filtered_df['ext_evap_energy'].iloc[i] == float('inf'):
                E_WIN_FILTERED[i] = 1

        cnf_cnf = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'cnf_cnf'].values[0]
        cnf_eva = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'cnf_eva'].values[0]
        cnf_non = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'cnf_non'].values[0]
        cnf_mix = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'cnf_coupled'].values[0]
        ext_cnf = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'ext_cnf'].values[0]
        ext_eva = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'ext_eva'].values[0]
        ext_non = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'ext_non'].values[0]
        ext_mix = combo_sum_df.loc[(combo_sum_df['id'] == dset1 + '_' + dset2), 'ext_coupled'].values[0]

        mean_recoveries = {}
        mean_areas = {}
        mean_no_stages = {}
        recoveries = {}
        areas = {}
        no_stages = {}

        cnf_win_len = len(file_df[(file_df['best_ternary']=='nanofiltration')])
        ext_win_len = len(file_df[(file_df['best_ternary']=='extraction')])
        rec_cnf_opt = np.zeros(cnf_win_len)
        rec_ext_opt = np.zeros(ext_win_len)
        area_cnf_opt = np.zeros(cnf_win_len)
        area_ext_opt = np.zeros(ext_win_len)
        n_cnf_sep = np.zeros(cnf_win_len)
        n_cnf_opt_con = np.zeros(cnf_win_len)
        n_ext_opt_con = np.zeros(ext_win_len)

        i = 0
        j = 0
        k = 0
        for _ in range(len(file_df)):
            if file_df['best_ternary'].iloc[i] == 'nanofiltration':
                rec_cnf_opt[j] = file_df['nf_coupled_recovery'].iloc[i]
                area_cnf_opt[j] = file_df['nf_coupled_total_area'].iloc[i]
                n_cnf_sep[j] = file_df['nf_evap_no_stages'].iloc[i]
                n_cnf_opt_con[j] = file_df['nf_coupled_no_stages'].iloc[i] - file_df['nf_evap_no_stages'].iloc[i]
                j += 1
            elif file_df['best_ternary'].iloc[i] == 'extraction':
                rec_ext_opt[k] = file_df['ext_coupled_recovery'].iloc[i]
                area_ext_opt[k] = file_df['ext_coupled_total_area'].iloc[i]
                if rec_ext_opt[k] == float('inf'):
                    rec_ext_opt[k] = 0
                n_ext_opt_con[k] = file_df['ext_coupled_no_stages'].iloc[i]
                k += 1
            i += 1

        mean_recoveries['nf_coupled'] = rec_cnf_opt.mean()
        mean_recoveries['ext_coupled'] = rec_ext_opt.mean()
        mean_areas['nf_coupled'] =  area_cnf_opt.mean()
        mean_areas['ext_coupled'] = area_ext_opt.mean()
        mean_no_stages['nf_coupled (ternary)'] = n_cnf_sep.mean()
        mean_no_stages['nf_coupled (binary)'] =  n_cnf_opt_con.mean()
        mean_no_stages['ext_coupled (binary)'] = n_ext_opt_con.mean()

        recoveries['nf_coupled'] = rec_cnf_opt
        recoveries['ext_coupled'] = rec_ext_opt
        areas['nf_coupled'] =  area_cnf_opt
        areas['ext_coupled'] = area_ext_opt
        no_stages['nf_coupled (ternary)'] = n_cnf_sep
        no_stages['nf_coupled (binary)'] =  n_cnf_opt_con
        no_stages['ext_coupled (binary)'] = n_ext_opt_con

        # classification

        win2 = np.zeros(length)
        for i in range(length):
            if filtered_df['best_ternary'].iloc[i] == 'nanofiltration':
                win2[i] = 1.0

        x_limit = 2
        y_limit = 10

        x = np.transpose(np.array([REJSEL]))
        y = np.transpose(np.array([DLOGP]))
        e = np.transpose(np.array([E_WIN_FILTERED]))
        e2 = np.transpose(np.array([win2]))

        CLASS_ARRAY = np.concatenate((x,y,e,e2),axis=1)

        class_df = pd.DataFrame(CLASS_ARRAY,columns=['X','Y','E','E2'])
        sampled_df = class_df[(class_df['X'] <= x_limit) & (class_df['Y'] <= y_limit)]
        sampled_length = len(sampled_df['X'])
        try:
            wei0, bia0, cv_score0, test_score0 = model.appdata_vis.class_for_energy(sampled_df['X'].to_numpy(),sampled_df['Y'].to_numpy(),sampled_df['E2'].to_numpy(),sampled_length)
        except:
            wei0 = 0
            bia0 = 0
            cv_score0 = 0
            test_score0 = 0

        scores_return = [cv_score0, test_score0]

        E_array, E2_array, X_array, Y_array = sampled_df['E'].to_numpy(), sampled_df['E2'].to_numpy(), sampled_df['X'].to_numpy(), sampled_df['Y'].to_numpy()

        classification = {
            'weight0' : wei0,
            'bias0' : bia0,
            'e_array' : E_array,
            'e_array2' : E2_array,
            'x_array' : X_array,
            'y_array' : Y_array,
            'scores' : scores_return,
            'x_limit' : x_limit,
            'y_limit' : y_limit
        }

        # outer ring: best technology where both are feasible, only NF feasible, only extraction feasible, infeasible;
        # inner ring: configuration of the concentration step (binary CNF / EVA / NES / none) within each class
        groups = ['both_nf', 'both_ext', 'only_nf', 'only_ext', 'infeasible']
        outer_vals = np.array([sum(pie_counts[g]) for g in groups], dtype=float)
        inner_vals = np.array([v for g in groups for v in pie_counts[g]], dtype=float)

        ### PLOTTING ###

        plt.rcParams.update({"font.size": 6})
        fig, ax = plt.subplots(2, 3, figsize=(18 / 2.45, 10 / 2.45),sharex=False,sharey = False,tight_layout=False, gridspec_kw={'height_ratios': [1, 1]})

        size = 0.3

        # cmap = plt.colormaps["tab20c"]
        # outer_colors = cmap(np.arange(2)*4)
        # inner_colors = cmap([1, 2, 3, 5,6,7])

        cmap = plt.colormaps["viridis"]
        c1 = 0.25
        c2 = 0.8
        outer_colors = cmap([c1, c2])
        inner_colors = cmap([c1,c1,c1,c1,c2,c2,c2,c2])
        inner_colors[0][3] = 0.75
        inner_colors[1][3] = 0.5
        inner_colors[2][3] = 0.25
        inner_colors[3] = [0.83,0.83,0.83,1]
        inner_colors[4][3] = 0.75
        inner_colors[5][3] = 0.5
        inner_colors[6][3] = 0.25
        inner_colors[7] = [0.83,0.83,0.83,1]
        grey = [0.83,0.83,0.83,1]
        only_colors = np.vstack([outer_colors[0], outer_colors[1]])  # same colours as the technologies, hatched
        inner_colors = np.vstack([inner_colors, inner_colors[:4], inner_colors[4:8], grey])  # only-NF / only-ext hatched
        outer_colors = np.vstack([outer_colors, only_colors, grey])

        outer_labels = ['Ternary NF', 'Extraction', 'Only NF\nfeasible', 'Only extraction\nfeasible', V.FEASIBILITY_LABELS['infeasible']]
        shares = 100 * outer_vals / outer_vals.sum()
        autopct = lambda v: f'{v:.0f}%' if v > 3 else None
        patches, texts, _ = ax[0,0].pie(outer_vals, radius=1, colors=outer_colors, wedgeprops=dict(width=size, edgecolor='w'),
                                        autopct=autopct, pctdistance=0.85,
                                        labels=[lab if sh > 3 else '' for lab, sh in zip(outer_labels, shares)])
        for i, patch in enumerate(patches):
            texts[i].set_color('k' if i >= 2 else patch.get_facecolor())
            if i in (2, 3):
                patch.set_hatch('////')

        inner_patches, _, inner_pct = ax[0,0].pie(inner_vals, radius=1-size, colors=inner_colors,
                                                  wedgeprops=dict(width=size, edgecolor='w'), autopct=autopct, pctdistance=0.75)
        for i in range(8, 16):  # only-NF / only-extraction configurations
            inner_patches[i].set_hatch('////')
        inner_pct[16].set_visible(False)  # infeasible: same slice as the outer ring, percentage shown once
        #labels =['CNF','Evaporation','Mix','CNF','Evaporation','Mix']
        #ax[0,0].legend()

        legend_elements = [Patch(facecolor=inner_colors[0],label='Binary CNF'),Patch(facecolor=inner_colors[4],label='Binary CNF'),
                           Patch(facecolor=inner_colors[1],label='EVA'),Patch(facecolor=inner_colors[5],label='EVA'),
                           Patch(facecolor=inner_colors[2],label='NES'),Patch(facecolor=inner_colors[6],label='NES'),
                           Patch(facecolor=inner_colors[3],label='None'),Patch(facecolor=inner_colors[7],label='None')]
    
        # legend_elements = [Patch(facecolor=grey_3,label='CNF'),Patch(facecolor=grey_2,label='EVA'),Patch(facecolor=grey_1,label='NES')]
    
        ax[0,0].legend(handles=legend_elements,loc='upper center',fontsize = 6,bbox_to_anchor=(0.5, -0.05), ncol=4)
        #labels =['CNF','Evaporation','Mix','CNF','Evaporation','Mix']
        #ax[0,0].legend()

        ax[0,0].set(aspect="equal")

        area = 1  # 0 to 15 point radii

        bia0 = classification['bias0']
        wei0 = classification['weight0']

        try:
            x_points0 = np.linspace(0,classification['x_limit'])
            y_points0 = wei0 * x_points0 + bia0
        except:
            pass

        aps = ax[0,1].scatter(
            classification['x_array'],
            classification['y_array'],
            s=area,
            c=classification['e_array'],      # <-- use c, not facecolors
            cmap='viridis_r',
            edgecolors='none',
            alpha=0.3
        )
        ax[0,1].set(xlim = (0,classification['x_limit']))
        ax[0,1].set(ylim = (0,classification['y_limit']))
        ax[0,1].set(xlabel='log(ρ) (–)', ylabel='ΔlogΨ (–)')
        cbar = plt.colorbar(aps,ax=ax[0,1]) # title = 'Energy win (ext_eva to cnf_opt) '+sol+'-'+mem
        cbar.set_label('Molar energy demand reduction (–)', rotation=270, labelpad = 15)
        try:
            ax[0,1].plot(x_points0,y_points0,color='k',linewidth = 1.5)

            if bia0 < 0:
                equation_str = 'log(ρ) > (ΔlogΨ+'+str(round(bia0,2))[1:]+')/'+str(round(wei0,2))
            else:
                equation_str = 'log(ρ) > (ΔlogΨ-'+str(round(bia0,2))+')/'+str(round(wei0,2))
            ax[0,1].text(0.05, 0.95, equation_str,
                        transform=ax[0,1].transAxes, verticalalignment='top',fontsize=6,bbox = dict(facecolor = 'white', alpha = 0.85, edgecolor='none'))
        except:
            pass

        #####

        if len(recoveries['nf_coupled']) != 0:
            ax[0, 2].hist(
                recoveries['nf_coupled'],
                bins=30,
                range=(0, 1),  # same clip range as before
                color=V.TECH_COLORS['nanofiltration'],
                alpha=0.5,
                edgecolor='black',
                linewidth=0.5,
                label='CNF recovery',
                weights=[100.0 / len(recoveries['nf_coupled'])] * len(recoveries['nf_coupled'])  # normalize to %
            )

        if len(recoveries['ext_coupled']) != 0:
            ax[0, 2].hist(
                recoveries['ext_coupled'],
                bins=30,
                range=(0, 1),
                color=V.TECH_COLORS['extraction'],
                alpha=0.5,
                edgecolor='black',
                linewidth=0.5,
                label='EXT recovery',
                weights=[100.0 / len(recoveries['ext_coupled'])] * len(recoveries['ext_coupled'])  # normalize to %
            )

        # Optional: set y-axis label to %
        ax[0, 2].set_ylabel("Frequency (%)")

        ax[0,2].legend(facecolor='white', fontsize=6, frameon=True, framealpha=0.85, edgecolor='white')
        ax[0,2].set(xlabel='Recovery (–)')

        ####

        d = 1

        if len(no_stages['nf_coupled (ternary)']) != 0:
            left_of_first_bin = no_stages['nf_coupled (ternary)'].min() - float(d)/2
            right_of_last_bin = no_stages['nf_coupled (ternary)'].max() + float(d)/2
            ax[1,0].hist(x=no_stages['nf_coupled (ternary)'], histtype='stepfilled', alpha=0.5, color=cmap(1),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='Ternary CNF')

        ax[1,0].set(xlim=(0,20),xlabel='Number of stages (–)',ylabel='Number of separations (–)')

        ####

        solvents = ['Acetonitrile', 'Toluene', 'Methanol']
        colors = cm.viridis(np.linspace(0, 1, len(solvents)))

        for solvent, color in zip(solvents, colors):
            subset = file_df[file_df['solvent'] == solvent]
            ax[1, 1].scatter(
                subset['similarity'],
                subset['energy_reduction'],
                label=solvent,
                color=color,
                alpha=0.7,
                s=area
            )
        ax[1, 1].set_ylabel('Molar energy demand reduction (–)')
        ax[1, 1].set_xlabel('Tanimoto similarity (–)')
        ax[1, 1].legend()

        #####

        solvents = [
            'Acetone', 'Acetonitrile', 'Ethanol', 'Methanol',
            'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran',
            'Toluene', 'Water'
        ]
        membrane_cols = [
            'membrane_GMT-oNF-2', 'membrane_DM150', 'membrane_DM300', 'membrane_SS336',
            'membrane_PMS600', 'membrane_NF270', 'membrane_NF90', 'membrane_DM500', 'membrane_PBI'
        ]

        membrane_labels = [col.replace('membrane_', '') for col in membrane_cols]

        colors = plt.cm.viridis(np.linspace(0, 1, len(membrane_cols)))

        # Data for plotting

        solvent_name_map = {
            "Dimethyl formamide": "DMF",
            "Methyl tetrahydrofuran": "MeTHF"
        }
        # Apply abbreviations for plotting labels
        solvents_display = [solvent_name_map.get(s, s) for s in solvents]

        plot_data = []
        for solvent in solvents:
            row = solv_sum_df[solv_sum_df['id'] == f"{dset1}_{dset2}_{solvent}"]
            if not row.empty:
                counts = row[membrane_cols].iloc[0].values
                total = row['datapoints'].iloc[0]
                percentages = (counts / total) * 100
                plot_data.append(percentages)
            else:
                plot_data.append(np.zeros(len(membrane_cols)))

        plot_data = np.array(plot_data)

        # Plot stacked bar chart
        bottom = np.zeros(len(solvents))
        for idx, (label, color) in enumerate(zip(membrane_labels, colors)):
            ax[1, 2].bar(
                solvents_display,  # use abbreviated names
                plot_data[:, idx],
                bottom=bottom,
                label=label,
                color=color,
                edgecolor='black',
                linewidth=0.2
            )
            bottom += plot_data[:, idx]

        # Formatting
        ax[1, 2].set_ylabel('Frequency (%)')
        ax[1, 2].set_ylim(0, 100)
        ax[1, 2].set_xticklabels(solvents_display, rotation=45, ha='right')
        ax[1, 2].legend(loc='upper left', fontsize=6, ncol=2)

        ####

        ax[1,0].legend(facecolor='white',fontsize=6,frameon=True,framealpha=0.85,edgecolor='white')

        plotlabels = ['a', 'b', 'c', 'd', 'e', 'f']
        for current_ax, label in zip(ax.flat, plotlabels):
            current_ax.text(-0.3, 0.97, label, transform=current_ax.transAxes, fontsize=6, fontweight='bold', va='top', ha='right')

        V.savefig(fig, V.si_path('f', f'{dset1}_{dset2}{suffix}'))
        plt.close(fig)


    solvents = [
        'Acetone', 'Acetonitrile', 'Ethanol', 'Methanol',
        'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran',
        'Toluene', 'Water'
    ]

    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]

    suffix = TEA_SUFFIX
    for dset1, dset2 in dataset_pairs:
        ternary_plot_c(dset1, dset2, suffix)


@V.figure('si_f_average', 'PLOT F: averages across dataset pairs (printed)')
def si_c_average():
    '''PLOT F: averages across dataset pairs (printed) [notebook cell 9]'''
    mpl.rcParams['svg.fonttype'] = 'none'

    def ternary_plot_c(dset1, dset2, suffix):
        ### DATA AND STATISTICS ###

        solv_sum_df = pd.read_csv(f'results_appdata/tea_statistics/statistics_by_solvent_and_combo{suffix}.csv')
        solvents = [
            'Acetone', 'Acetonitrile', 'Ethanol', 'Methanol',
            'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran',
            'Toluene', 'Water'
        ]
        membrane_cols = [
            'membrane_GMT-oNF-2', 'membrane_DM150', 'membrane_DM300', 'membrane_SS336',
            'membrane_PMS600', 'membrane_NF270', 'membrane_NF90', 'membrane_DM500', 'membrane_PBI'
        ]

        data_dict = {}
        for solvent in solvents:
            row = solv_sum_df[solv_sum_df['id'] == f"{dset1}_{dset2}_{solvent}"]
            if not row.empty:
                counts = np.sum(row[membrane_cols].iloc[0].values)
                #counts2 = np.sum(row[['cnf_cnf','cnf_eva','cnf_non','cnf_coupled']].iloc[0].values)
                total = row['datapoints'].iloc[0]
                percentages = (counts / total) * 100
                data_dict[solvent] = int(percentages)
            else:
                data_dict[solvent] = 0

        print(dset1,dset2)
        print(data_dict)
        return data_dict

        ####
    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]

    suffix = TEA_SUFFIX

    for dset1, dset2 in dataset_pairs:
        ternary_plot_c(dset1, dset2, suffix)

    solvents = [
        'Acetone', 'Acetonitrile', 'Ethanol', 'Methanol',
        'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran',
        'Toluene', 'Water'
    ]

    # Calculate averages across datasets
    average_data = {solvent: [] for solvent in solvents}
    for dset1, dset2 in dataset_pairs:
        data_dict = ternary_plot_c(dset1, dset2, suffix)
        for solvent in solvents:
            average_data[solvent].append(data_dict.get(solvent, 0))

    # Compute mean values
    average_data = {solvent: np.mean(values) for solvent, values in average_data.items()}
    print("Average across all dataset pairs:")
    for solvent, avg in average_data.items():
        print(f"{solvent}: {avg:.2f}%")


@V.figure('si_g', 'PLOT G: energy reduction by solvent and similarity level')
def si_d():
    '''PLOT G: energy reduction by solvent and similarity level [notebook cell 11]'''
    def set_alpha(color, alpha=1.0):
        r, g, b = mcolors.to_rgb(color)
        return (r, g, b, max(0, min(1, alpha)))



    def ternary_plot_d(dset1, dset2, suffix):
        solvents = V.SOLVENTS
        mean, sd = sim_level_stats(dset1, dset2, suffix, ['ternary', 'binary_or_ternary', 'energy_reduction', 'only_nf', 'only_ext'])
        fig, ax = plt.subplots(2, 1, figsize=(18 / 2.45, 10 / 2.45), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
        colors = V.SIMILARITY_COLORS
        bar_width, gap_between_metrics, gap_between_solvents = 0.12, 0.02, 0.25
        group_width = len(SIM_LEVELS) * 2 * (bar_width + gap_between_metrics) + gap_between_solvents
        group_starts = np.arange(len(solvents)) * group_width
        for i, solvent in enumerate(solvents):
            for j, lvl in enumerate(SIM_LEVELS):
                if (solvent, lvl) not in mean.index:
                    continue
                m, s = mean.loc[(solvent, lvl)], sd.loc[(solvent, lvl)]
                x_t = group_starts[i] + j * (2 * (bar_width + gap_between_metrics))
                ax[0].bar(x_t, m.ternary, yerr=s.ternary, width=bar_width, color=set_alpha(colors[lvl], 0.4), edgecolor='black',
                          error_kw=ERR, label=f"{lvl} - ternary" if i == 0 else "")
                ax[0].bar(x_t + bar_width + gap_between_metrics, m.binary_or_ternary, yerr=s.binary_or_ternary, width=bar_width,
                          color=set_alpha(colors[lvl], 1), edgecolor='black', error_kw=ERR,
                          label=f"{lvl} - binary/ternary" if i == 0 else "")
                x_e = x_t + (bar_width + gap_between_metrics) / 2
                ax[1].bar(x_e, m.energy_reduction, yerr=s.energy_reduction,
                          width=bar_width, color=colors[lvl], edgecolor='black', error_kw=ERR, label=lvl if i == 0 else "")
                # feasibility shares (% of all valid separations) overlaid on the energy-reduction bars
                ax[1].errorbar(x_e, m.only_nf, yerr=s.only_nf, fmt='D', ms=2.5, color='k', mfc='k', elinewidth=0.5,
                               capsize=1, label='Only NF feasible' if (i == 0 and j == 0) else None, zorder=3)
                ax[1].errorbar(x_e, m.only_ext, yerr=s.only_ext, fmt='^', ms=2.8, color='k', mfc='w', mew=0.6,
                               elinewidth=0.5, capsize=1, label='Only extraction feasible' if (i == 0 and j == 0) else None,
                               zorder=3)
        ax[0].set_ylabel("% of separations\n(both feasible)")
        ax[0].set_title("Ternary NF vs. Binary/Ternary NF performance (NF and extraction both feasible)")
        ax[0].legend(ncol=3, fontsize=5)
        ax[0].set_ylim((0, 100))
        ax[1].set_ylabel("Mean energy reduction (%)\n(both feasible)")
        ax[1].set_title("Energy reduction by similarity level; markers: % of all separations feasible only with NF / extraction")
        h, l = ax[1].get_legend_handles_labels()
        order = [l.index(x) for x in SIM_LEVELS + ['Only NF feasible', 'Only extraction feasible'] if x in l]
        ax[1].legend([h[k] for k in order], [l[k] for k in order], ncol=5, fontsize=5)
        ax[1].set_xticks(group_starts + group_width / 2 - gap_between_solvents / 2)
        ax[1].set_xticklabels(solvents, rotation=45, ha='right')
        ax[1].set_ylim((0, 100))
        plt.tight_layout()
        V.savefig(fig, V.si_path('g', f'{dset1}_{dset2}{suffix}'))
        plt.close(fig)


    for dset1, dset2 in V.DATASET_PAIRS:
        ternary_plot_d(dset1, dset2, TEA_SUFFIX)


def _heatmaps(sustainability):
    '''Heatmaps of replicate statistics per pair and solvent [notebook cell 13]: TEA metrics (SI H) or the
    sustainability metrics, GWP / OPEX per country and TAC per region (SI M).'''
    letter = 'm' if sustainability else 'h'

    def ternary_plot_e(stats, column_to_plot, plot_title, suffix):
        dataset_pairs = V.DATASET_PAIRS
        dset_labels = [V.pair_label(a, b) for a, b in dataset_pairs]
        solvents = V.SOLVENTS
        # cell text: percentages as integers; log quantities (median log10 rejection selectivity) with 2 decimals
        cell_fmt = '{:.2f}\n±{:.2f}' if column_to_plot.startswith('median_log') else '{:.0f}\n±{:.1f}'
        data_mx, sd_mx = np.full((len(solvents), len(dataset_pairs)), np.nan), np.full((len(solvents), len(dataset_pairs)), np.nan)
        for i, sol in enumerate(solvents):
            for j, (d1, d2) in enumerate(dataset_pairs):
                data_mx[i, j], sd_mx[i, j] = V.stat_lookup(stats, f"{d1}_{d2}_{sol}", column_to_plot)

        print(f"\n=== {column_to_plot} (mean ± SD over replicates) ===")
        print("Average by solvent:")
        for sol, val in zip(solvents, np.nanmean(data_mx, axis=1)):
            print(f"  {sol:25s}: {val:6.2f}")
        print("Average by dataset pair:")
        for dset, val in zip(dset_labels, np.nanmean(data_mx, axis=0)):
            print(f"  {dset:25s}: {val:6.2f}")
        if column_to_plot in V.uncertainty_statistics(suffix, 'solvent_and_combo'):
            print(f"Overall average (grand mean): {V.pm(*V.overall(column_to_plot, suffix, 'solvent_and_combo'), '{:.2f}')}")
        print(f"Largest replicate SD of a cell: {np.nanmax(sd_mx):.2f}")

        fig, ax = plt.subplots(figsize=(18 / 2.45, 11 / 2.45))
        im = ax.imshow(data_mx, cmap='viridis')
        ax.set_xticks(np.arange(len(dataset_pairs)), labels=dset_labels)
        ax.set_yticks(np.arange(len(solvents)), labels=solvents)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        for i in range(len(solvents)):
            for j in range(len(dataset_pairs)):
                if np.isfinite(data_mx[i, j]):
                    color = "k" if im.norm(data_mx[i, j]) >= 0.6 else "w"  # dark text on the light part of viridis
                    ax.text(j, i, cell_fmt.format(data_mx[i, j], sd_mx[i, j]), ha="center", va="center", color=color,
                            fontsize=4.5, linespacing=0.9)
        ax.set_title(plot_title)
        fig.colorbar(im, ax=ax, label=plot_title.replace('Mean ', ''), fraction=0.03, pad=0.02)
        fig.tight_layout()
        V.savefig(fig, V.si_path(letter, f'{column_to_plot}{suffix}'))
        plt.close(fig)

    metrics1 = [
        ('avg_e_win', 'Mean molar energy demand reduction (%)'),
        ('avg_recovery_increase', 'Mean additional recovery with NF (%)'),
        ('avg_highest_recovery', 'Mean highest recovery (%)'),
        ('avg_recovery_for_best', 'Mean recovery with energetically optimal separation (%)'),
        ('avg_recovery_coupled_extraction_cases', 'Mean solute recovery in extraction cases (%)'),
        ('avg_recovery_coupled_tertiary_cnf_cases', 'Mean solute recovery in ternary nanofiltration cases (%)'),
        ('avg_solvent_reduction', 'Mean solvent consumption reduction (%)'),
        ('ternary_cnf', 'Ternary nanofiltration share (%)'),
        ('median_log_rejsel', 'Median log10 rejection selectivity (–)'),
    ] + [(f'mean_{c}_{k}_reduction', f'Mean {"GWP" if k == "gwp" else "OPEX"} reduction ({c}) (%)')
         for k in ('gwp', 'cost') for c in V.COUNTRIES]
    # TAC reduction (sustainability layer; records where NF and extraction are both feasible), per region
    metrics_tac = [(f'{r}_tac_reduction', f'Mean TAC reduction ({r}) (%)') for r in V.REGIONS]

    # all metrics for both concentration ratios (statistics built on first use, ~1 min per ratio)
    sus_metrics = [m for m in metrics1 if m[0].startswith('mean_')]
    tea_metrics = [m for m in metrics1 if not m[0].startswith('mean_')]
    for suffix in ['_10_to_100', '_10_to_1000']:
        print(f"Generating SI Plot {letter.upper()} with suffix:", suffix)
        stats = V.uncertainty_statistics(suffix, 'solvent_and_combo')
        for col, title in (sus_metrics if sustainability else tea_metrics):
            ternary_plot_e(stats, col, title, suffix)
        if sustainability:
            tac = V.sus_table('statistics_by_solvent_and_combo', suffix)
            tac['id'] = tac['pair'] + '_' + tac['solvent']
            for col, title in metrics_tac:
                ternary_plot_e(tac, col, title, suffix)


@V.figure('si_h', 'PLOT H: TEA heatmaps (energy, recovery, solvent, technology) per pair and solvent')
def si_h_heatmaps():
    _heatmaps(sustainability=False)


@V.figure('si_m', 'PLOT M: sustainability heatmaps (GWP, OPEX per country; TAC per region) per pair and solvent')
def si_m_heatmaps():
    _heatmaps(sustainability=True)


@V.figure('si_k', 'PLOT K: GWP reduction by solvent and similarity level')
def si_f():
    '''PLOT K: GWP reduction by solvent and similarity level [notebook cell 15]'''
    # GWP reduction by solvent and similarity level (country_bars from the PLOT G cell)
    for dset1, dset2 in V.DATASET_PAIRS:
        country_bars(dset1, dset2, TEA_SUFFIX, 'gwp', V.si_path('k', f'{dset1}_{dset2}{TEA_SUFFIX}'))


@V.figure('si_l', 'PLOT L: OPEX reduction by solvent and similarity level')
def si_g():
    '''PLOT L: OPEX reduction by solvent and similarity level [notebook cell 17]'''
    # OPEX reduction by solvent and similarity level (country_bars from the PLOT G cell)
    for dset1, dset2 in V.DATASET_PAIRS:
        country_bars(dset1, dset2, TEA_SUFFIX, 'cost', V.si_path('l', f'{dset1}_{dset2}{TEA_SUFFIX}'))


@V.figure('si_b_npr', 'PLOT B: normalized PMI ratios')
def si_h_npr():
    '''PLOT B: normalized PMI ratios [notebook cell 19]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    # Assign colors based on solute_category
    separations = ['fda', 'fda_i','genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants', 'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']
    names = V.DATASET_LABELS

    # --- Create single figure and axis ---
    fig, ax = plt.subplots(4, 4, figsize=(18 / 2.54, 18 / 2.54), tight_layout=True, sharex=True, sharey=True)
    ax = ax.flatten()

    # === Scatter plot: NPR1 vs NPR2 ===

    for i, dset in enumerate(separations):
        file_path1 = f'results_appdata/geo/{dset}_geo_stats.csv'
        dset_stats = pd.read_csv(file_path1)
        ax[i].scatter(
            dset_stats['NPR1'],
            dset_stats['NPR2'],
            alpha=0.3,
            s=5,
            color=V.OKABE_ITO['blue'] if dset in ['fda', 'uspto_p', 'coconut', 'pigs'] else V.OKABE_ITO['orange'],
            edgecolors='none'
        )

        # add median lines:
        ax[i].axhline(dset_stats['NPR2'].median(), color='gray', linestyle='--', linewidth=0.5)
        ax[i].axvline(dset_stats['NPR1'].median(), color='gray', linestyle='--', linewidth=0.5)

        # === Labels and formatting ===
        ax[i].set_xlabel("NPR1 (PMI1/PMI3)")
        ax[i].set_ylabel("NPR2 (PMI2/PMI3)")
        ax[i].set_title(f"{names[dset]}", fontsize=6)

        ax[i].set_xlim(-0.03, 1.03)
        ax[i].set_ylim(0.4, 1.03)
    # fig.legend(markerscale=1, fontsize=5)

    for j in range(len(separations), len(ax)):
        fig.delaxes(ax[j])

    # === Save figure ===
    V.savefig(fig, V.si_path('b', 'npr'))

    V.show()


@V.figure('si_b_geo_tanimoto', 'PLOT B: geometric distance vs Tanimoto (writes geo_tanimoto_medians.csv)')
def si_h_geo_tanimoto():
    '''PLOT B: geometric distance vs Tanimoto (writes geo_tanimoto_medians.csv) [notebook cell 20]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    # Assign colors based on solute_category
    separations = ['fda', 'fda_i','genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants', 'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']
    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]
    names = V.DATASET_LABELS
    solvent = 'Acetonitrile'

    # --- Create single figure and axis ---
    fig, ax = plt.subplots(4, 4, figsize=(22 / 2.54, 22 / 2.54), tight_layout=True, sharex=False, sharey=False)
    ax = ax.flatten()

    # === Scatter plot: NPR1 vs NPR2 ===

    medians = []

    for i, (dset1, dset2) in enumerate(dataset_pairs):
        file_path = f'results_appdata/geo/{dset1}_{dset2}_tanimoto_and_geo_distance.csv'
        tea_path = f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv'

        df = V.read_tea(tea_path)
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

        df['log_rejection_selectivity'] = REJSEL
        # TEA files hold several uncertainty samples (sample_idx) per solute pair: collapse to the
        # per-pair median so the merge below yields one row per pair instead of duplicating it
        df = (df.groupby(['solute_smiles_1', 'solute_smiles_2'], as_index=False)
                ['log_rejection_selectivity'].median())

        dset_stats = pd.read_csv(file_path).drop_duplicates(
            subset=[f'input_solute_{dset1}', f'input_solute_{dset2}'])
        #merge rejection selectivity from df into dset_stats based on solute_smiles_1 and solute_smiles_2
        dset_stats = dset_stats.merge(df[['solute_smiles_1', 'solute_smiles_2', 'log_rejection_selectivity']], left_on=[f'input_solute_{dset1}', f'input_solute_{dset2}'], right_on=['solute_smiles_1', 'solute_smiles_2'], how='left')

        # Drop missing values
        dset_stats = dset_stats.dropna(subset=['log_rejection_selectivity', 'similarity', 'euclidean_dist_pca'])

        # Define normalization (set max if you want to clip or fix color range)
        vmin = 0.0
        vmax = 2.0  # you can replace with a manual number

        dset_stats_sorted = dset_stats.sort_values('log_rejection_selectivity')

        # Scatter plot
        sc = ax[i].scatter(
            dset_stats_sorted['similarity'],
            dset_stats_sorted['euclidean_dist_pca'],
            alpha=0.5,
            s=7.5,
            c=dset_stats_sorted['log_rejection_selectivity'],
            cmap='viridis',
            vmin=vmin,
            vmax=vmax,
            edgecolors='none'
        )

        # add median lines:
        ax[i].axhline(dset_stats['euclidean_dist_pca'].median(), color='gray', linestyle='--', linewidth=0.5)
        print(dset1,dset2,dset_stats['euclidean_dist_pca'].median())
        ax[i].axvline(dset_stats['similarity'].median(), color='gray', linestyle='--', linewidth=0.5)
        medians.append({'separation':V.pair_label(dset1, dset2),'median_similarity':dset_stats['similarity'].median(), 'median_euclidean_dist':dset_stats['euclidean_dist_pca'].median()})

        # === Labels and formatting ===
        ax[i].set_xlabel("Tanimoto similarity (–)")
        ax[i].set_ylabel("Geometric difference (–)")
        ax[i].set_title(V.pair_label(dset1, dset2), fontsize=6)

        #ax[i].set_xlim(-0.03, 1.03)
        ax[i].set_ylim(-0.05, 8)
    # fig.legend(markerscale=1, fontsize=5)

    # Create a single ScalarMappable for colorbar
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap='viridis')
    sm.set_array([])

    ax_cbar = ax[len(dataset_pairs)]
    ax_cbar.set_box_aspect(10)  # larger number = thinner bar
    cbar = fig.colorbar(sm, cax=ax_cbar, orientation='vertical', extend='max')  # values above vmax clipped
    cbar.set_label('Log Rejection selectivity (–)')

    for j in range(len(dataset_pairs)+1, len(ax)):
        fig.delaxes(ax[j])


    # === Save figure ===
    V.savefig(fig, V.si_path('b', 'geo_dist_tanimoto'))
    V.show()
    median_df = pd.DataFrame(medians)
    median_df.to_csv("results_appdata/geo/geo_tanimoto_medians.csv", index=False)


@V.figure('si_b_medians', 'PLOT B: medians')
def si_h_medians():
    '''PLOT B: medians [notebook cell 21]'''
    # Plot medians

    plt.rcParams.update({"font.size": 6})
    fig, ax = plt.subplots(figsize=(7/2.54, 7/2.54), tight_layout=True)

    median_df = pd.read_csv("results_appdata/geo/geo_tanimoto_medians.csv")

    # Example: assume there's a column called 'dataset'
    separations = median_df['separation'].unique()
    colors = V.categorical(len(separations))

    for i, dset in enumerate(separations):
        subset = median_df[median_df['separation'] == dset]
        ax.scatter(
            subset['median_similarity'],
            subset['median_euclidean_dist'],
            label=dset,
            s=20,
            alpha=0.7,
            color=colors[i % len(colors)],
            edgecolors='none'
        )

    ax.set_xlabel("Median Tanimoto similarity (–)")
    ax.set_ylabel("Median Geometric difference (–)")
    ax.legend(fontsize=5, markerscale=1)
    V.savefig(fig, V.si_path('b', 'medians'))
    V.show()


@V.figure('si_b_geo_mw', 'PLOT B: geometric distance vs MW / Tanimoto (writes mw_tanimoto_medians.csv)')
def si_h_geo_mw():
    '''PLOT B: geometric distance vs MW / Tanimoto (writes mw_tanimoto_medians.csv) [notebook cell 22]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    # Assign colors based on solute_category
    separations = ['fda', 'fda_i','genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants', 'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']
    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
        ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
        ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
        ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
    ]
    names = V.DATASET_LABELS
    solvent = 'Acetonitrile'

    # --- Create single figure and axis ---
    fig, ax = plt.subplots(4, 4, figsize=(22 / 2.54, 22 / 2.54), tight_layout=True, sharex=False, sharey=False)
    ax = ax.flatten()

    # === Scatter plot: NPR1 vs NPR2 ===

    medians = []

    for i, (dset1, dset2) in enumerate(dataset_pairs):
        file_path = f'results_appdata/geo/{dset1}_{dset2}_tanimoto_and_geo_distance.csv'
        tea_path = f'results_appdata/tea/{dset1}_{dset2}_{solvent}{TEA_SUFFIX}_results.csv'

        df = V.read_tea(tea_path)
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

        df['log_rejection_selectivity'] = REJSEL
        # TEA files hold several uncertainty samples (sample_idx) per solute pair: collapse to the
        # per-pair median so the merge below yields one row per pair instead of duplicating it
        df = (df.groupby(['solute_smiles_1', 'solute_smiles_2'], as_index=False)
                ['log_rejection_selectivity'].median())

        dset_stats = pd.read_csv(file_path).drop_duplicates(
            subset=[f'input_solute_{dset1}', f'input_solute_{dset2}'])

        from rdkit import Chem
        from rdkit.Chem import Descriptors

        # Function to compute molar weight from SMILES
        def mol_weight(smiles):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Descriptors.MolWt(mol)

        # Compute molar weights for both solutes
        dset_stats['MW_1'] = dset_stats[f'input_solute_{dset1}'].apply(mol_weight)
        dset_stats['MW_2'] = dset_stats[f'input_solute_{dset2}'].apply(mol_weight)
        dset_stats['MW_ratio'] = dset_stats['MW_1'] / dset_stats['MW_2']

        #merge rejection selectivity from df into dset_stats based on solute_smiles_1 and solute_smiles_2
        dset_stats = dset_stats.merge(df[['solute_smiles_1', 'solute_smiles_2', 'log_rejection_selectivity']], left_on=[f'input_solute_{dset1}', f'input_solute_{dset2}'], right_on=['solute_smiles_1', 'solute_smiles_2'], how='left')

        # Drop missing values
        dset_stats = dset_stats.dropna(subset=['log_rejection_selectivity', 'similarity', 'MW_ratio'])

        # Define normalization (set max if you want to clip or fix color range)
        vmin = 0.0
        vmax = 2.0  # you can replace with a manual number

        dset_stats_sorted = dset_stats.sort_values('log_rejection_selectivity')

        # Scatter plot
        sc = ax[i].scatter(
            dset_stats_sorted['similarity'],
            dset_stats_sorted['MW_ratio'],
            alpha=0.5,
            s=7.5,
            c=dset_stats_sorted['log_rejection_selectivity'],
            cmap='viridis',
            vmin=vmin,
            vmax=vmax,
            edgecolors='none'
        )

        # add median lines:
        ax[i].axhline(dset_stats['MW_ratio'].median(), color='gray', linestyle='--', linewidth=0.5)
        print(dset1,dset2,dset_stats['MW_ratio'].median())
        ax[i].axvline(dset_stats['similarity'].median(), color='gray', linestyle='--', linewidth=0.5)
        medians.append({'separation':V.pair_label(dset1, dset2),'median_similarity':dset_stats['similarity'].median(), 'median_MW_ratio':dset_stats['MW_ratio'].median()})

        # === Labels and formatting ===
        ax[i].set_xlabel("Tanimoto similarity (–)")
        ax[i].set_ylabel("Molar weight ratio (–)")
        ax[i].set_title(V.pair_label(dset1, dset2), fontsize=6)

        #ax[i].set_xlim(-0.03, 1.03)
        ax[i].set_ylim(-0.05, 8)
    # fig.legend(markerscale=1, fontsize=5)

    # Create a single ScalarMappable for colorbar
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap='viridis')
    sm.set_array([])

    ax_cbar = ax[len(dataset_pairs)]
    ax_cbar.set_box_aspect(10)  # larger number = thinner bar
    cbar = fig.colorbar(sm, cax=ax_cbar, orientation='vertical', extend='max')  # values above vmax clipped
    cbar.set_label('Log Rejection selectivity (–)')

    for j in range(len(dataset_pairs)+1, len(ax)):
        fig.delaxes(ax[j])

    # Add horizontal colorbar under the figure
    # Define colorbar axes: [left, bottom, width, height] in figure coordinates (0–1)
    # cbar_ax = fig.add_axes([0.3, -0.05, 0.4, 0.02])
    # cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    # cbar.set_label('Log Rejection selectivity (–)')

    # === Save figure ===
    V.savefig(fig, V.si_path('b', 'geo_mw_tanimoto'))
    V.show()
    median_df = pd.DataFrame(medians)
    median_df.to_csv("results_appdata/geo/mw_tanimoto_medians.csv", index=False)


@V.figure('si_b_pca', 'PLOT B: PCA space of all datasets')
def si_h_pca():
    '''PLOT B: PCA space of all datasets [notebook cell 23]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    # --- Datasets and naming ---
    datasets = ['fda', 'fda_i','genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants', 'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']


    names = V.DATASET_LABELS

    # --- Load combined PCA data ---
    combined_df = pd.read_csv('results_appdata/geo/combined_geo_stats_with_pca.csv')

    # --- Assign colors per dataset ---
    unique_datasets = combined_df['source_dataset'].unique()
    colors = V.categorical(len(unique_datasets))
    color_map = dict(zip(unique_datasets, colors))

    # --- Prepare figure and axes ---
    n = len(unique_datasets)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(22 / 2.54, 22 / 2.54),
        tight_layout=True,
        sharex=False, sharey=False
    )
    axes = axes.flatten()

    # --- Determine global limits for consistent scaling ---
    xlim = (-6, 6)
    ylim = (-4, 4)

    # --- Plot each dataset in its own subplot ---
    for i, dset in enumerate(unique_datasets):
        ax = axes[i]
        subset = combined_df[combined_df['source_dataset'] == dset]
    
        ax.scatter(
            subset['PCA1'],
            subset['PCA2'],
            color=color_map[dset],
            alpha=0.3,
            s=6
        )
    
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        #Plot medians also:
        ax.axhline(subset['PCA2'].median(), color='black', linestyle='-', linewidth=0.7)
        ax.axvline(subset['PCA1'].median(), color='black', linestyle='-', linewidth=0.7)
        ax.set_title(names.get(dset, dset), fontsize=6)
        ax.grid(True, linestyle='--', linewidth=0.3, alpha=0.5)
    
        if i % ncols == 0:
            ax.set_ylabel("PCA2")
        else:
            pass
            #ax.set_yticklabels([])
        if i >= (nrows - 1) * ncols:
            ax.set_xlabel("PCA1")
        else:
            pass
            #ax.set_xticklabels([])

    # --- Remove any empty subplots ---
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    # --- Save and show ---
    #fig.suptitle("Molecular geometric PCA space by dataset", fontsize=7, y=1.02)
    V.savefig(fig, V.si_path('b', 'all_datasets_pca_space_subplots'))
    V.show()


def class_order(score):
    '''
    Impurity-class labels ordered by score (pd.Series indexed by label), ascending (first = bottom row), with the
    '(known)' and '(alert)' variants of a genotoxin class kept next to each other (classes ordered by their best
    variant; known before alert), Hydrazide next to Hydrazine, and 'Other' always last (bottom).
    '''
    base = pd.Series([lab.rsplit(' (', 1)[0] if lab.endswith((' (known)', ' (alert)')) else lab for lab in score.index],
                     index=score.index)
    family = base.replace({'Hydrazide': 'Hydrazine'})
    family_score = score.groupby(family).max()
    return sorted(score.index, key=lambda lab: (base[lab] != 'Other', family_score[family[lab]], family[lab],
                                                base[lab] == 'Hydrazine', lab.endswith(' (known)')))


@V.figure('si_p_class_bars', 'PLOT P: impurity classes, energy reduction')
def si_i_class_bars():
    '''PLOT P: impurity classes, energy reduction [notebook cell 25]'''
    CLASS_TAB = V.class_statistics(TEA_SUFFIX)
    DSET1_COLORS = V.DSET1_COLORS
    METRICS = [('avg_e_win', 'Mean energy reduction (%)'), ('ternary_cnf', 'Ternary NF share (%)'),
               ('avg_solvent_reduction', 'Solvent consumption reduction (%)')]

    fig, axes = plt.subplots(2, 3, figsize=(18 / 2.54, 16 / 2.54), sharex='col',
                             gridspec_kw={'height_ratios': [CLASS_TAB.query("dset2 == 'genotoxic'")['impurity_label'].nunique(),
                                                            CLASS_TAB.query("dset2 == 'catalyst'")['impurity_label'].nunique()]})
    for r, dset2 in enumerate(['genotoxic', 'catalyst']):
        tab = CLASS_TAB[CLASS_TAB['dset2'] == dset2]
        order = class_order(tab.groupby('impurity_label')['avg_e_win'].mean())  # barh: last label on top
        n = tab.pivot(index='impurity_label', columns='dset1', values='n_pairs').reindex(order)
        ylabels = [f"{lab} ({'/'.join(str(int(v)) if np.isfinite(v) else '–' for v in n.loc[lab, ['fda', 'uspto_p']])})"
                   for lab in order]
        y = np.arange(len(order))
        h = 0.38
        for c, (metric, xlabel) in enumerate(METRICS):
            ax = axes[r, c]
            for k, dset1 in enumerate(['fda', 'uspto_p']):
                sub = tab[tab['dset1'] == dset1].set_index('impurity_label').reindex(order)
                ax.barh(y + (k - 0.5) * h, sub[metric], xerr=sub[metric + '_sd'], height=h, color=DSET1_COLORS[dset1],
                        error_kw=ERR, label=V.dset_label(dset1))
                mean, _ = V.stat_lookup(pair_stats(), V.pair_id(dset1, dset2), metric)
                ax.axvline(mean, color=DSET1_COLORS[dset1], ls='--', lw=0.5)
            ax.set_yticks(y, labels=ylabels if c == 0 else [])
            ax.set_ylim(-0.6, len(order) - 0.4)
            if r == 1:
                ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_title(f'X / {V.dset_label(dset2)}  (n: {V.dset_label("fda")} / {V.dset_label("uspto_p")})',
                             fontsize=6, loc='left')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5, frameon=False, ncol=2, loc='upper right')
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    V.savefig(fig, V.si_path('p', 'class_bars'))
    plt.close(fig)

    cols = ['dset1', 'dset2', 'impurity_label', 'n_pairs'] + [m for m, _ in METRICS] + [m + '_sd' for m, _ in METRICS]
    CLASS_TAB[cols].sort_values(['dset2', 'dset1', 'avg_e_win'], ascending=[True, True, False]).round(2)


@V.figure('si_o', 'PLOT O: impurity classes per solvent, per dataset pair')
def si_i_class_solvent():
    '''PLOT O: impurity classes per solvent [notebook cell 26]'''
    # --- I2: class x solvent heatmaps of the energy reduction ---------------------------------------------
    df_all = V.load_all(TEA_SUFFIX)
    df_all = df_all[V.both_feasible(df_all)]  # energy reduction: NF and extraction both feasible
    cls_df = V.impurity_classes(df_all[df_all['dset2'].isin(['genotoxic', 'catalyst'])])
    rep = 100 * cls_df.groupby(['dset1', 'dset2', 'impurity_label', 'solvent', 'sample_idx'])['energy_reduction'].mean()
    cls_mean = rep.groupby(level=[0, 1, 2, 3]).mean()
    cls_sd = rep.groupby(level=[0, 1, 2, 3]).std(ddof=1)

    for dset1, dset2 in [('fda', 'genotoxic'), ('uspto_p', 'genotoxic'), ('fda', 'catalyst'), ('uspto_p', 'catalyst')]:
        m = cls_mean.loc[(dset1, dset2)].unstack('solvent').reindex(columns=V.SOLVENTS)
        s = cls_sd.loc[(dset1, dset2)].unstack('solvent').reindex(columns=V.SOLVENTS)
        order = class_order(m.mean(axis=1))[::-1]  # highest class on top
        m, s = m.loc[order], s.loc[order]
        fig, ax = plt.subplots(figsize=(12 / 2.54, (2 + 0.55 * len(order)) / 2.54))
        im = ax.imshow(m.to_numpy(), cmap='viridis', vmin=0, vmax=100, aspect='auto')  # same scale for all classes
        ax.set_xticks(range(len(V.SOLVENTS)), labels=[V.abbr(x) for x in V.SOLVENTS], rotation=45, ha='right')
        ax.set_yticks(range(len(order)), labels=order)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iloc[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.0f}\n±{s.iloc[i, j]:.1f}', ha='center', va='center', fontsize=4.5, linespacing=0.9,
                            color='k' if v > 60 else 'w')
        ax.set_title(f'{V.pair_label(dset1, dset2)}: mean energy reduction (%), both feasible', fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='%')
        plt.tight_layout()
        V.savefig(fig, V.si_path('o', f'class_solvent_{dset1}_{dset2}'))
        plt.close(fig)


@V.figure('si_q_opti_status', 'PLOT Q: optimization screening details')
def si_j():
    '''PLOT Q: optimization screening details [notebook cell 28]'''
    opti_screening_figure(V.si_path('q', 'opti_status'))


def opti_screening_figure(out_path):
    '''Optimization screening: status shares per pair and NF energy reduction vs the TEA NF design (SI Q, main).'''
    opti = V.load_opti(solvents=['Acetonitrile'], suffix=TEA_SUFFIX)
    opti_pairs = [p for p in [V.pair_id(*dp) for dp in V.DATASET_PAIRS] if p in set(opti['pair'])]
    OI = V.OKABE_ITO
    status_order = [('optimal', 'Optimal', OI['blue']), ('tnf_not_converged', 'Not converged (TEA design kept)', OI['yellow']),
                    ('tnf_no_init', 'No feasible initialization', OI['vermillion']),
                    ('tea_copied_stage_cap', 'Stage cap (TEA copied)', OI['sky_blue']), ('tnf_infeasible', 'TNF infeasible (TEA)', V.GREY)]
    counts = opti.groupby('pair')['opt_status'].value_counts(normalize=True).mul(100).unstack(fill_value=0).reindex(opti_pairs)
    print(counts.round(1))

    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 5.5 / 2.54), gridspec_kw={'width_ratios': [1.3, 1]})
    left = np.zeros(len(opti_pairs))
    for key, label, color in status_order:
        vals = counts.get(key, 0 * left)
        axes[0].barh([V.pair_label_from_id(p) for p in opti_pairs], vals, left=left, color=color, label=label,
                     edgecolor='w', linewidth=0.3)
        left += np.asarray(vals)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel('Screened records (%)')
    axes[0].legend(fontsize=4.5, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.22))

    ok = opti[opti['opt_status'] == 'optimal']
    data = [100 * ok.loc[ok['pair'] == p, 'cmp_opt_nf_vs_tea_nf_reduction'].dropna() for p in opti_pairs]
    axes[1].boxplot(data, orientation='horizontal', widths=0.5, showfliers=False, medianprops=dict(color='k', lw=0.8),
                    boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    for i, d in enumerate(data, start=1):
        axes[1].scatter(d, i + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)), s=2, color=V.OKABE_ITO['blue'], alpha=0.4)
    axes[1].set_yticks(range(1, len(opti_pairs) + 1), labels=[])
    axes[1].invert_yaxis()
    axes[1].set_xlabel('NF energy reduction vs TEA NF design (%)')
    plt.tight_layout()
    V.savefig(fig, out_path, bbox_inches='tight')
    plt.close(fig)


@V.figure('si_n_solvent_tradeoff', 'PLOT N: solvent consumption trade-off')
def si_k():
    '''PLOT N: solvent consumption trade-off [notebook cell 30]'''
    df_all = V.load_all(TEA_SUFFIX)
    df_all = df_all[V.both_feasible(df_all)]  # NF and extraction both feasible (solvent use compared)
    nf_best = df_all[df_all['best_ternary'] == 'nanofiltration']
    inc = V.solvent_consumption_increase(nf_best)
    share = (100 * inc.groupby([nf_best['solvent'], nf_best['sample_idx']]).mean()).groupby(level=0)
    share_mean, share_sd = share.mean().reindex(V.SOLVENTS), share.std(ddof=1).reindex(V.SOLVENTS)
    cases = nf_best[inc]
    for s in V.SOLVENTS:
        c = cases[cases['solvent'] == s]
        ratio = (c['tnf_solvent_consumption'] / c['ext_solvent_consumption']).median()
        print(f"{s:24s} increase in {V.pm(share_mean[s], share_sd[s])} % of NF-best cases | median TNF "
              f"{1e3 * c['tnf_solvent_consumption'].median():.3g} vs extraction {1e3 * c['ext_solvent_consumption'].median():.3g} "
              f"L/mol (median ratio {ratio:.2g}, n = {len(c)})")
    print(f"All solvents: {V.pm(*(lambda v: (v.mean(), v.std(ddof=1)))(100 * inc.groupby(nf_best['sample_idx']).mean()))} % of NF-best cases")

    fig, axes = plt.subplots(2, 1, figsize=(12 / 2.54, 9 / 2.54), sharex=True, gridspec_kw={'height_ratios': [1, 2]})
    x = np.arange(len(V.SOLVENTS))
    axes[0].bar(x, share_mean, yerr=share_sd, color=V.GREY, edgecolor='k', linewidth=0.4, error_kw=ERR)
    axes[0].set_ylabel('NF-best cases with\nhigher solvent use (%)\n(both feasible)')

    w = 0.35
    for off, col, color, label in [(-w / 2 - 0.02, 'tnf_solvent_consumption', V.TECH_COLORS['nanofiltration'], 'Ternary NF (dilution)'),
                                   (w / 2 + 0.02, 'ext_solvent_consumption', V.TECH_COLORS['extraction'], 'Extraction (extractor)')]:
        data = [1e3 * cases.loc[cases['solvent'] == s, col].replace(np.inf, np.nan).dropna() for s in V.SOLVENTS]
        bp = axes[1].boxplot(data, positions=x + off, widths=w, whis=(5, 95), showfliers=False, patch_artist=True,
                             medianprops=dict(color='k', lw=0.8), boxprops=dict(lw=0.4), whiskerprops=dict(lw=0.4),
                             capprops=dict(lw=0.4))
        for b in bp['boxes']:
            b.set_facecolor(color)
        axes[1].plot([], [], 's', color=color, label=label)
    axes[1].set_yscale('log')
    axes[1].set_ylabel('Solvent consumption (L mol$^{-1}$)')
    axes[1].set_xticks(x, labels=[V.abbr(s) for s in V.SOLVENTS], rotation=45, ha='right')
    axes[1].legend(fontsize=5, frameon=False)
    plt.tight_layout()
    V.savefig(fig, V.si_path('n', 'solvent_tradeoff'))
    plt.close(fig)


@V.figure('si_e_membrane_confidence', 'PLOT E: membrane selection and its confidence')
def si_l():
    '''PLOT E: membrane selection and its confidence [notebook cell 32]'''
    CONF_BINS = [0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9]
    CONF_LABELS = ['< 0.2', '0.2–0.4', '0.4–0.6', '0.6–0.8', '≥ 0.8']
    CONF_COLORS = plt.get_cmap(V.SEQ_CMAP)(np.linspace(0.05, 0.95, len(CONF_LABELS)))

    mem_df = V.load_all(TEA_SUFFIX, columns=['sample_idx', 'pair_idx', 'membrane', 'membrane_selection_confidence',
                                             'membrane_selection_probabilities'], cache=False)
    # one row per solute pair (membrane and its probabilities do not depend on the replicate)
    mem_df = mem_df[mem_df['sample_idx'] == 0].copy()
    mem_df['conf_bin'] = pd.cut(mem_df['membrane_selection_confidence'], CONF_BINS, labels=CONF_LABELS, right=False)

    fig, axes = plt.subplots(3, 3, figsize=(18 / 2.54, 15 / 2.54), sharey=True)
    for ax, sol in zip(axes.flat, V.SOLVENTS):
        d = mem_df[mem_df['solvent'] == sol]
        n = len(d)
        share = 100 * pd.crosstab(d['membrane'], d['conf_bin'], dropna=False).reindex(columns=CONF_LABELS, fill_value=0) / n
        probs = pd.DataFrame([json.loads(p) for p in d['membrane_selection_probabilities']]).fillna(0)
        expected = 100 * probs.mean()
        order = expected.index.union(share.index)
        order = sorted(order, key=lambda m: (-share.sum(axis=1).get(m, 0), -expected.get(m, 0)))
        share = share.reindex(order, fill_value=0)
        x = np.arange(len(order))
        bottom = np.zeros(len(order))
        for lab, color in zip(CONF_LABELS, CONF_COLORS):
            ax.bar(x, share[lab], bottom=bottom, color=color, edgecolor='k', linewidth=0.3, width=0.7)
            bottom += share[lab].to_numpy()
        ax.scatter(x, expected.reindex(order, fill_value=0), marker='D', s=8, color='k', zorder=3)
        ax.set_xticks(x, labels=order, rotation=45, ha='right', fontsize=6)
        ax.set_title(f'{V.abbr(sol)} (n = {n})', fontsize=7)
        for m in order:
            s = share.loc[m]
            if s.sum() > 0:
                conf = d.loc[d['membrane'] == m, 'membrane_selection_confidence']
                print(f'{sol:24s} {m:10s} selected {s.sum():5.1f} % | prob.-weighted {expected.get(m, 0):5.1f} % | '
                      f'median confidence {conf.median():.2f} | confidence ≥ 0.5: {100 * (conf >= 0.5).mean():4.1f} % of its selections')
    for ax in axes[:, 0]:
        ax.set_ylabel('Solute pairs (%)')
    handles = [Patch(facecolor=c, edgecolor='k', linewidth=0.3, label=l) for l, c in zip(CONF_LABELS, CONF_COLORS)]
    handles.append(Line2D([], [], marker='D', ls='', color='k', markersize=3, label='Probability-weighted share'))
    fig.legend(handles=handles, title='Selection confidence', loc='upper center', ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=6, title_fontsize=6)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    V.savefig(fig, V.si_path('e', 'membrane_confidence'))
    plt.close(fig)
    print(f"All solvents: median confidence {mem_df['membrane_selection_confidence'].median():.2f}; "
          f"selections with confidence ≥ 0.5: {100 * (mem_df['membrane_selection_confidence'] >= 0.5).mean():.1f} %")


@V.figure('si_i', 'PLOT I: solvent exchange, evaporative vs NF')
def si_m():
    '''PLOT I: solvent exchange, evaporative vs NF [notebook cell 34]'''
    solvents = V.SOLVENTS
    n_sol = len(solvents)
    OFF = ~np.eye(n_sol, dtype=bool)
    SWAP_FEED_CONC = 10.0       # mol/m3, TEA feed concentration of the main solute (appdata_tea.MAX_REFERENCE_CONCENTRATION)
    N_PAIRS = 1000              # solute pairs sampled for the matrices
    # NF exchange (constant-volume diafiltration)
    EXCHANGE_FLUX = 10.0        # L m-2 h-1, design flux
    P_MAX = 30e5                # Pa, maximum applied pressure (TEA feed pressure, energetics.initiate_separation_parameters_appdata)
    PUMP_EFF = 0.85             # TEA pump efficiency
    EXCHANGE_RESIDUAL = 0.01    # volume fraction of the original solvent left after the exchange
    PERM_SPELLING = {'Methyl tetrahydrofuran': '2-Methyltetrahydrofuran', 'Dimethyl formamide': 'Dimethylformamide'}

    # --- exchange energies [J/mol product] ---------------------------------------------------------
    evap_energy = np.array([energetics.evaporation_energy(SWAP_FEED_CONC, np.inf, {
        'solvent': s, 'solvent_recovery': False, 'heat_integration_eff': 0.5, 'evap_eff': 2.6}) for s in solvents])

    perm_table = pd.read_csv('data/appdata/permeance_data.csv', index_col=0)
    perm_lmhbar = pd.Series({s: perm_table[PERM_SPELLING.get(s, s)].median() for s in solvents})
    perm_si = perm_lmhbar * 1e-8 / 3600             # LMH/bar -> m3 m-2 s-1 Pa-1
    flux_si = EXCHANGE_FLUX * 1e-3 / 3600           # LMH -> m3 m-2 s-1
    v0 = 1 / SWAP_FEED_CONC                         # m3 solvent per mol product
    n_dia = np.log(1 / EXCHANGE_RESIDUAL)           # diavolumes
    _trapz = getattr(np, 'trapezoid', None) or np.trapz

    def nf_exchange_energy(p_orig, p_new):
        v = np.linspace(0, n_dia, 2001)             # diavolumes permeated
        x = np.exp(-v)                              # original-solvent fraction in retentate (= permeate)
        dp = np.minimum(flux_si / (x * p_orig + (1 - x) * p_new), P_MAX)
        return v0 * _trapz(dp, v) / PUMP_EFF

    nf_energy = np.array([[0.0 if i == j else nf_exchange_energy(perm_si.iloc[i], perm_si.iloc[j])
                           for j in range(n_sol)] for i in range(n_sol)])
    print(f'NF exchange: {n_dia:.2f} diavolumes ({n_dia * v0 * 1e3:.0f} L new solvent per mol product), '
          f'flux {EXCHANGE_FLUX} LMH, Δp ≤ {P_MAX / 1e5:.0f} bar')
    for s, e, p in zip(solvents, evap_energy, perm_lmhbar):
        print(f'{s:24s} evaporative exchange {e:.3g} J/mol | median permeance {p:.2f} LMH/bar '
              f'-> Δp (pure solvent) {min(flux_si / (p * 1e-8 / 3600), P_MAX) / 1e5:.1f} bar')
    print(f'NF exchange energy: {nf_energy[OFF].min():.3g}–{nf_energy[OFF].max():.3g} J/mol '
          f'(evaporative: {evap_energy.min():.3g}–{evap_energy.max():.3g} J/mol)')

    PENALTIES = {'none': (None, 'no exchange energy'),
                 'evaporation': (np.repeat(evap_energy[:, None], n_sol, axis=1), 'evaporative exchange'),
                 'nf': (nf_energy, 'NF exchange')}

    # --- NF route energies of sampled solute pairs in every solvent --------------------------------
    big_df = V.load_all(TEA_SUFFIX, columns=['sample_idx', 'solute_smiles_1', 'solute_smiles_2', 'nf_coupled_energy'])
    big_df = big_df.assign(pair_key=big_df['pair'] + '|' + big_df['solute_smiles_1'] + '|' + big_df['solute_smiles_2'])
    keys = big_df['pair_key'].drop_duplicates().sample(n=min(N_PAIRS, big_df['pair_key'].nunique()), random_state=42)
    energy_mx = big_df[big_df['pair_key'].isin(keys)].pivot_table(index=['pair_key', 'sample_idx'], columns='solvent',
                                                                   values='nf_coupled_energy', aggfunc='first')[solvents]

    def exchange_matrices(E, penalty=None):
        # E: (pairs, solvents) NF energies of one replicate; penalty[i, j]: exchange energy from i to j.
        # Returns % improved cases, mean % reduction, % infeasible -> feasible
        mx1, mx2, mx3 = (np.full((n_sol, n_sol), np.nan) for _ in range(3))
        finite = np.isfinite(E)
        for i in range(n_sol):
            for j in range(n_sol):
                if i == j:
                    continue
                e1, e2 = E[:, i], E[:, j] + (0 if penalty is None else penalty[i, j])
                f1, f2 = finite[:, i], finite[:, j]
                good, red = np.zeros(len(e1)), np.zeros(len(e1))
                inf_to_fin = (~f1) & f2
                good[inf_to_fin], red[inf_to_fin] = 1, 1
                better = f1 & f2 & (e1 > e2)
                good[better], red[better] = 1, (e1[better] - e2[better]) / e1[better]
                mx1[i, j], mx2[i, j], mx3[i, j] = 100 * good.mean(), 100 * red.mean(), 100 * inf_to_fin.mean()
        return mx1, mx2, mx3

    def draw_matrix(ax, mat, title, vmin, vmax, fmt='{:.0f}', norm=None, cmap=V.SEQ_CMAP, ylabels=True):
        masked = np.ma.masked_invalid(mat)
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad('#EEEEEE')
        im = ax.imshow(masked, cmap=cm, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm)
        labels = [V.abbr(s) for s in solvents]
        ax.set_xticks(np.arange(n_sol), labels=labels, rotation=45, ha='right', rotation_mode='anchor')
        ax.set_yticks(np.arange(n_sol), labels=labels if ylabels else [])
        for i in range(n_sol):
            for j in range(n_sol):
                if np.isfinite(mat[i, j]):
                    frac = im.norm(mat[i, j])
                    ax.text(j, i, fmt.format(mat[i, j]), ha='center', va='center', fontsize=5,
                            color='k' if frac >= 0.6 else 'w')
        ax.set_xlabel('Solvent switched to')
        if ylabels:
            ax.set_ylabel('Original solvent')
        ax.set_title(title, fontsize=7)
        return im

    # --- exchange energies -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(17 / 2.54, 8 / 2.54))
    evap_mx = np.where(OFF, PENALTIES['evaporation'][0], np.nan)
    nf_mx = np.where(OFF, nf_energy, np.nan)
    norm = LogNorm(vmin=10 ** np.floor(np.log10(np.nanmin(nf_mx))), vmax=10 ** np.ceil(np.log10(np.nanmax(evap_mx))))
    draw_matrix(axes[0], evap_mx / 1e6, 'Evaporative exchange', None, None, fmt='{:.2g}',
                norm=LogNorm(norm.vmin / 1e6, norm.vmax / 1e6))
    im = draw_matrix(axes[1], nf_mx / 1e6, 'NF exchange (diafiltration)', None, None, fmt='{:.2g}',
                     norm=LogNorm(norm.vmin / 1e6, norm.vmax / 1e6), ylabels=False)
    fig.colorbar(im, ax=axes, label='Exchange energy (MJ mol$^{-1}$)', fraction=0.025, pad=0.02)
    V.savefig(fig, V.si_path('i', 'exchange_energy'), bbox_inches='tight')
    plt.close(fig)

    # --- exchange matrices per version -------------------------------------------------------------
    summary = []
    for key, (penalty, label) in PENALTIES.items():
        reps = [exchange_matrices(g.to_numpy(), penalty) for _, g in energy_mx.groupby(level='sample_idx')]
        m1, m2, m3 = (np.array([r[x] for r in reps]) for x in range(3))
        rep_improved, rep_red = np.nanmean(m1, axis=(1, 2)), np.nanmean(m2, axis=(1, 2))
        summary.append({'version': label, 'improved': rep_improved.mean(), 'improved_sd': rep_improved.std(ddof=1),
                        'reduction': rep_red.mean(), 'reduction_sd': rep_red.std(ddof=1),
                        'inf_to_fin': np.nanmean(m3)})
        print(f'{label:22s}: improved cases {V.pm(rep_improved.mean(), rep_improved.std(ddof=1))} % '
              f'(of which infeasible -> feasible {np.nanmean(m3):.1f} %) | mean reduction {V.pm(rep_red.mean(), rep_red.std(ddof=1))} % '
              f'(off-diagonal mean; ± SD over replicates); max cell SD {np.nanmax(m1.std(axis=0, ddof=1)):.1f} / '
              f'{np.nanmax(m2.std(axis=0, ddof=1)):.1f} pp')
        fig, axes = plt.subplots(1, 2, figsize=(17 / 2.54, 8 / 2.54))
        im1 = draw_matrix(axes[0], m1.mean(axis=0), f'Cases improved by the switch (%)\n{label}', 0, 100)
        im2 = draw_matrix(axes[1], m2.mean(axis=0), f'Mean energy reduction (%)\n{label}', 0, 100, ylabels=False)
        fig.colorbar(im2, ax=axes, label='%', fraction=0.025, pad=0.02)
        V.savefig(fig, V.si_path('i', f'exchange_matrix_{key}'), bbox_inches='tight')
        plt.close(fig)

    # --- summary of the three versions -------------------------------------------------------------
    summary = pd.DataFrame(summary)
    fig, ax = plt.subplots(figsize=(9 / 2.54, 6 / 2.54))
    x, w = np.arange(len(summary)), 0.38
    ax.bar(x - w / 2, summary['improved'], w, yerr=summary['improved_sd'], color=V.OKABE_ITO['blue'], edgecolor='k',
           linewidth=0.4, error_kw=ERR, label='Cases improved')
    ax.bar(x - w / 2, summary['inf_to_fin'], w, color='none', edgecolor='k', linewidth=0.4, hatch='////',
           label='of which infeasible → feasible')
    ax.bar(x + w / 2, summary['reduction'], w, yerr=summary['reduction_sd'], color=V.OKABE_ITO['orange'], edgecolor='k',
           linewidth=0.4, error_kw=ERR, label='Mean energy reduction')
    ax.set_xticks(x, labels=['No exchange\nenergy', 'Evaporative\nexchange', 'NF\nexchange'])
    ax.set_ylabel('% (mean over solvent switches)')
    ax.set_ylim(0, 1.45 * summary['improved'].max())
    ax.legend(fontsize=5, frameon=False, ncol=2, loc='upper center', handlelength=1.5, columnspacing=1.2,
              borderaxespad=0.3)
    plt.tight_layout()
    V.savefig(fig, V.si_path('i', 'exchange_summary'))
    plt.close(fig)


@V.figure('si_n_abatement', 'PLOT N: CO2 abatement cost')
def si_o():
    '''PLOT N: CO2 abatement cost [notebook cell 37]'''
    AC_COLS = [f'{r}_abatement_cost_{b}' for r in V.REGIONS for b in ('opex', 'tac')]
    ac_all = V.load_sustainability(TEA_SUFFIX, columns=AC_COLS, tea_columns=V.FEASIBILITY_COLUMNS)
    feas = V.feasibility_class(ac_all)
    ac_df = ac_all[(feas == 'both').to_numpy()]  # panel a: NF and extraction both feasible

    fig, axes = plt.subplots(1, 2, figsize=(18 / 2.54, 7.5 / 2.54), gridspec_kw={'width_ratios': [1.4, 1]})
    ax = axes[0]
    grid = np.linspace(0, 100, 401)
    for r in V.REGIONS:
        for basis, ls in (('tac', '-'), ('opex', '--')):
            curves = []
            for rep, g in ac_df.groupby('sample_idx'):
                v = np.sort(g[f'{r}_abatement_cost_{basis}'].dropna().to_numpy())
                if len(v):
                    curves.append(np.interp(grid, np.linspace(0, 100, len(v)), v))
            if curves:
                ax.plot(grid, np.median(curves, axis=0), ls=ls, color=V.REGION_COLORS[r], lw=1,
                        label=f'{V.REGION_LABELS[r]}' if basis == 'tac' else None)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_yscale('symlog', linthresh=100)
    ax.set_xlabel('Records with CO$_2$ abatement (both routes feasible), sorted (%)')
    ax.set_ylabel('Abatement cost (USD t$^{-1}$ CO$_2$eq)')
    ax.plot([], [], 'k-', lw=1, label='TAC basis')
    ax.plot([], [], 'k--', lw=1, label='OPEX basis')
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    ax.set_title('a', loc='left', fontweight='bold')

    # Panel b: full breakdown of ALL valid records (per replicate, mean ± SD) by feasibility class (model.feasibility);
    # the records where NF and extraction are both feasible are split by their abatement cost (panel a):
    #   win-win:            abatement cost < 0 (CO2 avoided at a saving)
    #   at a cost:          abatement cost >= 0
    #   no CO2 saving:      the best route does not emit less (mostly: extraction-evaporation is best)
    CATS = [('winwin', 'Both feasible: win–win (cost < 0)', V.OKABE_ITO['bluish_green']),
            ('cost', 'Both feasible: abatement at a cost', V.OKABE_ITO['vermillion']),
            ('nosaving', 'Both feasible: reference is best', V.GREY),
            ('only_nf', V.FEASIBILITY_LABELS['only_nf'], V.TECH_COLORS['nanofiltration']),
            ('only_ext', V.FEASIBILITY_LABELS['only_ext'], V.TECH_COLORS['extraction']),
            ('infeasible', V.FEASIBILITY_LABELS['infeasible'], '#555555')]
    rows = []
    for basis in ('tac', 'opex'):
        for r in V.REGIONS:
            v = ac_all[f'{r}_abatement_cost_{basis}']
            cat = pd.Series(np.select([feas != 'both', v < 0, v >= 0], [feas, 'winwin', 'cost'], 'nosaving'),
                            index=ac_all.index)
            shares = (pd.crosstab(ac_all['sample_idx'], cat, normalize='index') * 100).reindex(columns=[c for c, _, _ in CATS],
                                                                                                 fill_value=0)
            rows.append({'basis': basis, 'region': r, **{f'{c}': shares[c].mean() for c, _, _ in CATS},
                         **{f'{c}_sd': shares[c].std(ddof=1) for c, _, _ in CATS},
                         'median': v[(feas == 'both').to_numpy()].median()})
    br = pd.DataFrame(rows)
    for row in br.itertuples(index=False):
        comparable = row.winwin + row.cost + row.nosaving
        print(f"{V.REGION_LABELS[row.region]:7s} {row.basis.upper():4s} basis: win-win {V.pm(row.winwin, row.winwin_sd)} %, "
              f"at a cost {V.pm(row.cost, row.cost_sd)} %, reference best {row.nosaving:.1f} % (both feasible) | only NF "
              f"{row.only_nf:.1f} %, only extraction {row.only_ext:.1f} %, infeasible {row.infeasible:.1f} % of all records "
              f"| win-win {100 * row.winwin / comparable:.1f} % of the both-feasible records | median abatement cost "
              f"{row.median:.3g} USD/t")

    ax = axes[1]
    w, gap = 0.38, 0.06
    xt, xl = [], []
    for i, r in enumerate(V.REGIONS):
        for k, basis in enumerate(('tac', 'opex')):
            x = i + (k - 0.5) * (w + gap)
            row = br[(br['region'] == r) & (br['basis'] == basis)].iloc[0]
            bottom = 0
            for c, label, color in CATS:
                ax.bar(x, row[c], w, bottom=bottom, color=color, edgecolor='k', lw=0.3,
                       label=label if (i == 0 and k == 0) else None)
                if row[c] >= 2:
                    ax.errorbar(x, bottom + row[c], yerr=row[f'{c}_sd'], color='k', **ERR)
                bottom += row[c]
            xt.append(x)
            xl.append(basis.upper())
    ax.set_xticks(xt, labels=xl, fontsize=5)
    for i, r in enumerate(V.REGIONS):
        ax.text(i, -0.12, V.REGION_LABELS[r], transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Valid records (%)')
    ax.legend(fontsize=5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.08), ncol=2)
    ax.set_title('b', loc='left', fontweight='bold')
    plt.tight_layout()
    V.savefig(fig, V.si_path('n', 'abatement_cost'), bbox_inches='tight')
    plt.close(fig)


@V.figure('si_n_decarbonization', 'PLOT N: grid decarbonization')
def si_p():
    '''PLOT N: grid decarbonization [notebook cell 39]'''
    decarbonization_figure(V.si_path('n', 'decarbonization'))


def decarbonization_figure(out_path, width_cm=18, height_cm=5.5, nrows=1, ncols=4, title_fontsize=7, legend_ncol=4,
                           area_cm=None, inside_labels=False):
    '''
    GWP reduction today and under grid-decarbonization scenarios, per region (SI N: 1 x 4, 18 cm; main: 2 x 2, 9 cm).
    inside_labels: region names as text inside the axes (upper left) instead of panel titles.
    area_cm: total drawing-area height (cm; rows equal, gaps between rows as laid out). out_path None: not saved.
    Returns the drawing-area height (cm).
    '''
    YEARS = [2030, 2035, 2050]
    SCEN = ['STEPS', 'APS']
    cols = [f'{r}_gwp_energy_reduction' for r in V.REGIONS] + [f'{r}_gwp_energy_reduction_base_elheat' for r in V.REGIONS]
    cols += [f'{r}_gwp_energy_reduction_{s}{y}_{h}' for r in V.REGIONS for s in SCEN for y in YEARS for h in ('fossilheat', 'elheat')]
    ov = V.sus_table('statistics_overall', TEA_SUFFIX)
    dec = ov[cols + [c + '_sd' for c in cols]]

    fig, axes = plt.subplots(nrows, ncols, figsize=(width_cm / 2.54, height_cm / 2.54), sharey=True, sharex=True,
                             squeeze=False)
    xs = [2023] + YEARS
    for ax, r in zip(axes.flat, V.REGIONS):
        for h, color, base_col in (('fossilheat', V.OKABE_ITO['blue'], f'{r}_gwp_energy_reduction'),
                                   ('elheat', V.OKABE_ITO['vermillion'], f'{r}_gwp_energy_reduction_base_elheat')):
            for s, ls in zip(SCEN, ('-', '--')):
                c = [base_col] + [f'{r}_gwp_energy_reduction_{s}{y}_{h}' for y in YEARS]
                m = dec[c].iloc[0].to_numpy()
                e = dec[[k + '_sd' for k in c]].iloc[0].to_numpy()
                # main (area_cm): small markers so that the SD whiskers (~0.3 pp) are not hidden behind them
                ax.errorbar(xs, m, yerr=e, color=color, ls=ls, marker='o', ms=1.2 if area_cm is not None else 2.5,
                            lw=0.8 if area_cm is not None else 1, capsize=1.2, elinewidth=0.6, capthick=0.6)
            print(f"{V.REGION_LABELS[r]:7s} {h}: today {V.pm(dec[base_col].iloc[0], dec[base_col + '_sd'].iloc[0])} % -> "
                  + ' | '.join(f"{s} 2050 {V.pm(dec[f'{r}_gwp_energy_reduction_{s}2050_{h}'].iloc[0], dec[f'{r}_gwp_energy_reduction_{s}2050_{h}_sd'].iloc[0])} %" for s in SCEN))
        if inside_labels:
            ax.text(0.05, 0.95, V.REGION_LABELS[r], transform=ax.transAxes, ha='left', va='top', fontsize=title_fontsize)
        else:
            ax.set_title(V.REGION_LABELS[r], fontsize=title_fontsize, pad=2)
        # base year of the grid intensities (data/appdata/sustainability/grid_scenarios.csv)
        ax.set_xticks(xs, labels=[str(x) for x in xs], rotation=90 if area_cm is not None else 45)
    if nrows > 1:
        fig.supylabel('GWP reduction (%)', fontsize=mpl.rcParams['font.size'], x=0.01)   # one label for the grid
    else:
        for ax in axes[:, 0]:
            ax.set_ylabel('GWP reduction (%)')
    handles = [plt.Line2D([], [], color=V.OKABE_ITO['blue'], lw=1, label='Fossil heat (TEA factor)'),
               plt.Line2D([], [], color=V.OKABE_ITO['vermillion'], lw=1, label='Electrified heat'),
               plt.Line2D([], [], color='k', ls='-', lw=1, label='STEPS'),
               plt.Line2D([], [], color='k', ls='--', lw=1, label='APS')]
    plt.tight_layout()
    if area_cm is not None:
        H = fig.get_size_inches()[1] * 2.54
        gap = (axes[0, 0].get_position().y0 - axes[1, 0].get_position().y1) * H if nrows > 1 else 0.15
        V.stack_axes_heights(fig, [(list(row), (area_cm - (nrows - 1) * gap) / nrows) for row in axes], gap_cm=gap)
    if nrows > 1:   # shared y label next to the tick labels (fixed 0.7 cm left of the axes)
        W = fig.get_size_inches()[0] * 2.54
        fig._supylabel.set_x(axes[0, 0].get_position().x0 - 0.7 / W)
        fig._supylabel.set_ha('right')
    fig.legend(handles=handles, loc='lower center', ncol=legend_ncol, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, 1.0), handlelength=2, columnspacing=1)
    H = fig.get_size_inches()[1] * 2.54
    area_cm = (max(a.get_position().y1 for a in axes.flat) - min(a.get_position().y0 for a in axes.flat)) * H
    if out_path is not None:
        V.savefig(fig, out_path, bbox_inches='tight')
    plt.close(fig)
    return area_cm   # height of the drawing area (top of the first row to bottom of the last row), cm


@V.figure('si_n_capex_tac', 'PLOT N: CAPEX and total annualized cost')
def si_q():
    '''PLOT N: CAPEX and total annualized cost [notebook cell 41]'''
    red_cols = [f'{r}_{k}_reduction' for r in V.REGIONS for k in ('opex', 'tac', 'gwp_energy', 'tac_incl_solvent', 'gwp_total')]
    red = V.sus_table('statistics_overall', TEA_SUFFIX)
    cap_df = V.load_sustainability(TEA_SUFFIX, columns=['capex_ref', 'capex_best'],
                                   tea_columns=['best_ternary'] + V.FEASIBILITY_COLUMNS)
    cap_df = cap_df[V.both_feasible(cap_df)]  # CAPEX compared where NF and extraction are both feasible
    for r in V.REGIONS:
        print(f"{V.REGION_LABELS[r]:7s} OPEX {V.pm(red[f'{r}_opex_reduction'].iloc[0], red[f'{r}_opex_reduction_sd'].iloc[0])} % | "
              f"TAC {V.pm(red[f'{r}_tac_reduction'].iloc[0], red[f'{r}_tac_reduction_sd'].iloc[0])} % | "
              f"GWP energy {V.pm(red[f'{r}_gwp_energy_reduction'].iloc[0], red[f'{r}_gwp_energy_reduction_sd'].iloc[0])} % | "
              f"(tables only: TAC incl. solvent {V.pm(red[f'{r}_tac_incl_solvent_reduction'].iloc[0], red[f'{r}_tac_incl_solvent_reduction_sd'].iloc[0])} %, "
              f"GWP incl. solvent {V.pm(red[f'{r}_gwp_total_reduction'].iloc[0], red[f'{r}_gwp_total_reduction_sd'].iloc[0])} %)")

    fig = plt.figure(figsize=(18 / 2.54, 12 / 2.54))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    x, w = np.arange(len(V.REGIONS)), 0.26
    for i, (k, color, label) in enumerate([('opex', V.OKABE_ITO['sky_blue'], 'OPEX'), ('tac', V.OKABE_ITO['blue'], 'TAC'),
                                           ('gwp_energy', V.OKABE_ITO['orange'], 'GWP')]):
        c = [f'{r}_{k}_reduction' for r in V.REGIONS]
        ax.bar(x + (i - 1) * w, red[c].iloc[0], w, yerr=red[[k_ + '_sd' for k_ in c]].iloc[0], color=color,
               edgecolor='k', lw=0.4, error_kw=ERR, label=label)
    ax.set_xticks(x, labels=[V.REGION_LABELS[r] for r in V.REGIONS])
    ax.set_ylabel('Reduction (%)')
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    ax.set_title('a', loc='left', fontweight='bold')

    ax = fig.add_subplot(gs[0, 1])
    sens = V.sus_table('sensitivity', TEA_SUFFIX).query("region == 'EUR'").set_index('case')
    labels = {'default': 'Default\n(10 t/a)', 'capacity_1t': '1 t/a', 'capacity_100t': '100 t/a',
              'membrane_housing_x3': 'Housing\ncost ×3', 'discount_5pct_20y': '5 %, 20 a'}
    sens = sens.reindex([k for k in labels if k in sens.index])
    y = np.arange(len(sens))
    ax.barh(y, sens['tac_reduction'], xerr=sens['tac_reduction_sd'], color=[V.OKABE_ITO['blue']] + [V.GREY] * (len(sens) - 1),
            edgecolor='k', lw=0.4, error_kw=ERR)
    ax.set_yticks(y, labels=[labels[k] for k in sens.index], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel('TAC reduction, EU (%)')
    ax.set_xlim(left=0)
    ax.set_title('c', loc='left', fontweight='bold')
    print(sens[['tac_reduction', 'tac_reduction_sd']].round(2))

    ax = fig.add_subplot(gs[1, :])
    nf = cap_df[cap_df['best_ternary'] == 'nanofiltration'].replace(np.inf, np.nan)
    xs = np.arange(len(V.SOLVENTS))
    for off, col, color, label in [(-0.2, 'capex_best', V.TECH_COLORS['nanofiltration'], 'Ternary NF route (best)'),
                                   (0.2, 'capex_ref', V.TECH_COLORS['extraction'], 'Extraction–evaporation')]:
        data = [nf.loc[nf['solvent'] == s, col].dropna() / 1e6 for s in V.SOLVENTS]
        bp = ax.boxplot(data, positions=xs + off, widths=0.35, whis=(10, 90), showfliers=False, patch_artist=True,
                        medianprops=dict(color='k', lw=0.8), boxprops=dict(lw=0.4), whiskerprops=dict(lw=0.4),
                        capprops=dict(lw=0.4))
        for b in bp['boxes']:
            b.set_facecolor(color)
        ax.plot([], [], 's', color=color, label=label)
    ax.set_yscale('log')
    ax.set_ylim(1e-1, 1e6)
    ax.set_ylabel('CAPEX (M USD)\n(whiskers 10–90 %, axis clipped)')
    ax.set_xticks(xs, labels=[V.abbr(s) for s in V.SOLVENTS], rotation=45, ha='right')
    ax.legend(fontsize=6, frameon=False, ncol=2)
    ax.set_title('b', loc='left', fontweight='bold')
    for s in V.SOLVENTS:
        d = nf[nf['solvent'] == s]
        print(f"{s:24s} NF-best records: median CAPEX NF route {d['capex_best'].median() / 1e6:.2f} M USD vs "
              f"extraction-evaporation {d['capex_ref'].median() / 1e6:.3g} M USD")
    plt.tight_layout()
    V.savefig(fig, V.si_path('n', 'capex_tac'), bbox_inches='tight')
    plt.close(fig)


def reduction_map(cty, col, title, out_path, width_cm=None, font_pt=None, dtick=None):
    '''
    Country choropleth of a reduction column (plotly, viridis over the data range; NaN = no data) -> png + svg.
    width_cm: physical size (svg at 96 px/in, png at 600 dpi) with font_pt text and a slim colorbar; otherwise the SI
    default (900 x 450 px).
    '''
    v = cty[col].dropna()
    # full viridis range over the data (the country spread is small: rounding the range to whole % compressed
    # all countries into a few similar colours)
    lo, hi = np.floor(10 * v.min()) / 10, np.ceil(10 * v.max()) / 10
    fig = px.choropleth(cty, locations='iso_alpha', color=col, hover_name='country', color_continuous_scale='Viridis',
                        range_color=[lo, hi], labels={col: title})
    fig.update_layout(coloraxis_colorbar=dict(tickformat='.1f'))
    fig.update_layout(geo=dict(showframe=False, showcoastlines=False, projection_type='equirectangular'),
                      margin=dict(l=0, r=0, t=0, b=0), width=900, height=450)
    scale = 2
    if width_cm is not None:
        px_cm = 96 / 2.54
        fs = font_pt * 96 / 72   # pt -> px
        fig.update_layout(width=round(width_cm * px_cm), height=round(width_cm * px_cm / 2),
                          font=dict(size=fs, family='Arial'),
                          coloraxis_colorbar=dict(thickness=round(0.15 * px_cm), len=0.6, ticklen=2, xpad=2,
                                                  tickfont=dict(size=fs), title=dict(font=dict(size=fs), side='right')))
        fig.update_traces(marker_line_width=0.3)   # thin borders at the physical size
        scale = 600 / 96
    if dtick is not None:
        fig.update_layout(coloraxis_colorbar=dict(tickmode='linear', tick0=0, dtick=dtick))
    fig.write_image(out_path + '.png', scale=scale)
    fig.write_image(out_path + '.svg')
    print(f"{title}: {v.min():.1f}–{v.max():.1f} % over {len(v)} countries (mean SD {cty[col + '_sd'].mean():.2f} pp)")


@V.figure('si_n_tac_map', 'PLOT N: TAC reduction map (plotly)')
def si_r():
    '''PLOT N: TAC reduction map (plotly) [notebook cell 43]'''
    cty = V.sus_table('sustainability_by_country', TEA_SUFFIX)
    # countries without national energy prices: no TAC / OPEX result (shown as no data, not as 0 %)
    no_price = cty['s_h_usd_kwh'].isna() | cty['s_e_usd_kwh'].isna()
    cty.loc[no_price, ['tac_reduction', 'opex_reduction']] = np.nan
    print(f'{int(no_price.sum())} countries without national heat / electricity price -> no TAC result')
    import os
    reduction_map(cty, 'tac_reduction', 'TAC reduction (%)', V.si_path('n', 'tac_reduction_map'))
    print(cty[['country', 'opex_reduction', 'tac_reduction', 'gwp_energy_reduction']].describe().round(1))


@V.figure('si_j_infeasible', 'PLOT J: infeasible separations by solvent and membrane')
def si_s():
    '''PLOT J: infeasible separations (neither NF nor extraction feasible, % of the valid records) by solvent and
    membrane, mean ± SD over the replicate datasets. Invalid records are not part of any analysis.'''
    RATIOS = [('_10_to_100', '10 → 100'), ('_10_to_1000', '10 → 1000')]
    cols = ['membrane', 'sample_idx'] + V.FEASIBILITY_COLUMNS
    mats, sds = {}, {}
    for suf, _ in RATIOS:
        d = V.load_all(suf, columns=cols, cache=False)
        d['infeasible'] = V.feasibility_class(d) == 'infeasible'
        rep = 100 * d.groupby(['solvent', 'membrane', 'sample_idx'])['infeasible'].mean()  # per replicate dataset
        mats[suf] = rep.groupby(level=[0, 1]).mean().unstack('membrane')
        sds[suf] = rep.groupby(level=[0, 1]).std(ddof=1).unstack('membrane')
        print(f"{suf}: infeasible {100 * d['infeasible'].mean():.1f} % of {len(d)} valid records")

    membranes = [m for m in V.MEMBRANES if any(m in t.columns for t in mats.values())]
    solvents = list(V.SOLVENTS)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e0e0e0')
    label = f'{V.FEASIBILITY_LABELS["infeasible"]} separations (% of separations)'
    mats = {k: v.reindex(index=solvents, columns=membranes) for k, v in mats.items()}
    sds = {k: v.reindex(index=solvents, columns=membranes) for k, v in sds.items()}
    vmax = max(1.0, np.nanmax([m.to_numpy() for m in mats.values()]))
    fig, axes = plt.subplots(1, 2, figsize=(18 / 2.54, 8 / 2.54), constrained_layout=True)
    for i, (suf, ratio_label) in enumerate(RATIOS):
        ax = axes[i]
        m, sd = mats[suf].to_numpy(dtype=float), sds[suf].to_numpy(dtype=float)
        im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
        for (r, c), v in np.ndenumerate(m):
            if np.isfinite(v):
                ax.text(c, r, f'{v:.0f}\n±{sd[r, c]:.1f}' if v >= 10 else f'{v:.1f}\n±{sd[r, c]:.1f}', ha='center',
                        va='center', fontsize=4.5, linespacing=0.9, color='k' if v > 0.6 * vmax else 'w')
        ax.set_xticks(range(len(membranes)), labels=membranes, rotation=45, ha='right', fontsize=5.5)
        ax.set_yticks(range(len(solvents)), labels=[V.abbr(x) for x in solvents] if i == 0 else [], fontsize=5.5)
        ax.set_title('ab'[i], loc='left', fontweight='bold')
        ax.set_title(f'$c_1/c_2$ {ratio_label}', fontsize=6)
        ax.tick_params(length=0)
    fig.colorbar(im, ax=axes, shrink=0.8, label=label)
    V.savefig(fig, V.si_path('j', 'infeasible'))
    V.show()


@V.figure('si_e_membrane_sensitivity', 'PLOT E: membrane-selection confidence vs error correlation rho (sensitivity)')
def si_t():
    '''
    PLOT E: sensitivity of the membrane-selection confidence (probability that the selected membrane is the best
    one) to the error correlation rho of the two solutes (appdata_membrane_selection_sensitivity.py), with the
    previous ensemble method for comparison. The selected membrane does not depend on rho.
    '''
    import glob
    files = sorted(f for f in glob.glob('results_appdata/membrane_selection_sensitivity/*.csv')
                   if not f.endswith('_summary.csv'))
    if not files:
        raise FileNotFoundError('no results in results_appdata/membrane_selection_sensitivity/')
    df = pd.concat([pd.read_csv(f).assign(pair=os.path.basename(f)[:-4]) for f in files], ignore_index=True)
    rho_cols = sorted([c for c in df.columns if c.startswith('confidence_rho_')], key=lambda c: float(c.split('_')[-1]))
    rhos = [float(c.split('_')[-1]) for c in rho_cols]
    RHO_TEA = 0.5
    print(f"{len(df)} pair-solvent records from {len(files)} dataset pairs: "
          f"{', '.join(V.pair_label_from_id(p) for p in df['pair'].unique())}")
    print(f"selected membrane differs from the TEA input in {100 * (df['selected_membrane'] != df['membrane_in_tea_input']).mean():.2f} %")
    for c in ['confidence_ensemble'] + rho_cols:
        print(f"{c:24s} median {df[c].median():.3f} | >= 0.5: {100 * (df[c] >= 0.5).mean():5.1f} % | "
              f">= 0.9: {100 * (df[c] >= 0.9).mean():4.1f} %")

    cmap = plt.get_cmap(V.SEQ_CMAP)
    rho_colors = {r: cmap(0.1 + 0.8 * i / max(1, len(rhos) - 1)) for i, r in enumerate(rhos)}
    fig, axes = plt.subplots(1, 3, figsize=(18 / 2.54, 6.5 / 2.54), gridspec_kw={'width_ratios': [1.2, 1.2, 1]})

    # a: distribution of the confidence per method
    ax = axes[0]
    cols = ['confidence_ensemble'] + rho_cols
    labels = ['Ensemble'] + [f'γ = {r:g}' for r in rhos]
    colors = [V.GREY] + [rho_colors[r] for r in rhos]
    bp = ax.boxplot([df[c].dropna() for c in cols], widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color='k', lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5),
                    capprops=dict(lw=0.5))
    for b, c, col in zip(bp['boxes'], colors, cols):
        b.set_facecolor(c)
        if col == f'confidence_rho_{RHO_TEA:g}':
            b.set_linewidth(1.4)
    ax.set_xticks(range(1, len(cols) + 1), labels=labels, rotation=45, ha='right', fontsize=5.5)
    ax.set_ylabel('Selection confidence (–)')
    ax.set_ylim(0, 1)
    ax.set_title('a', loc='left', fontweight='bold')

    # b: share of pairs with confidence >= 0.5 vs rho, per solvent (+ all solvents)
    ax = axes[1]
    sol_colors = V.SOLVENT_COLORS  # 'All' is black
    for sol, g in df.groupby('solvent'):
        ax.plot(rhos, [100 * (g[c] >= 0.5).mean() for c in rho_cols], '-o', ms=2, lw=0.8, color=sol_colors.get(sol, 'k'),
                label=V.abbr(sol))
        ax.plot(-0.12, 100 * (g['confidence_ensemble'] >= 0.5).mean(), 'x', ms=3, color=sol_colors.get(sol, 'k'))
    ax.plot(rhos, [100 * (df[c] >= 0.5).mean() for c in rho_cols], '-', color='k', lw=1.6, label='All')
    ax.plot(-0.12, 100 * (df['confidence_ensemble'] >= 0.5).mean(), 'kx', ms=4)
    ax.axvline(RHO_TEA, color='k', ls=':', lw=0.6)
    ax.set_xticks([-0.12] + rhos, labels=['Ens.'] + [f'{r:g}' for r in rhos])
    ax.set_xlabel('Error correlation γ (–)')
    ax.set_ylabel('Pairs with confidence ≥ 0.5 (%)')
    ax.legend(fontsize=4.5, frameon=False, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.25))
    ax.set_title('b', loc='left', fontweight='bold')

    # c: confidence vs number of candidate membranes (rho used in the TEA)
    ax = axes[2]
    col = f'confidence_rho_{RHO_TEA:g}'
    ns = sorted(df['n_membranes'].unique())
    ax.boxplot([df.loc[df['n_membranes'] == n, col] for n in ns], positions=range(len(ns)), widths=0.6, whis=(5, 95),
               showfliers=False, patch_artist=True, boxprops=dict(lw=0.5, facecolor=rho_colors[RHO_TEA]),
               medianprops=dict(color='k', lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    ax.plot(range(len(ns)), [1 / n for n in ns], 'k--', lw=0.6, label='1 / n (random choice)')
    ax.set_xticks(range(len(ns)), labels=[str(n) for n in ns])
    ax.set_xlabel('Candidate membranes (–)')
    ax.set_ylabel(f'Selection confidence, γ = {RHO_TEA:g} (–)')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=5, frameon=False)
    ax.set_title('c', loc='left', fontweight='bold')
    plt.tight_layout()
    V.savefig(fig, V.si_path('e', 'membrane_selection_sensitivity'))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Decision robustness (main figure: all solvents; SI J: per solvent)
# ---------------------------------------------------------------------------------------------

# (key, legend label, color); p = share of the parameter samples in which ternary NF is the best ternary process
ROBUSTNESS_CATEGORIES = [('robust_nf', 'NF best in all samples', V.TECH_COLORS['nanofiltration']),
                         ('majority_nf', 'NF best in more than half of the samples', V.OKABE_ITO['sky_blue']),
                         ('minority_nf', 'NF best in at most half of the samples', V.GREY),
                         ('robust_other', 'NF never best', V.TECH_COLORS['extraction'])]


def robustness_decisions(rob):
    '''Adds the decision category (ROBUSTNESS_CATEGORIES keys) to V.decision_robustness output.'''
    p = rob['p_nf_best']
    return rob.assign(decision=np.select([p == 1, p > 0.5, p > 0], ['robust_nf', 'majority_nf', 'minority_nf'],
                                         'robust_other'))


def robustness_records(suffix=TEA_SUFFIX):
    '''
    V.decision_robustness with decision categories over the records where at least one technology (NF or extraction)
    is feasible: per solute pair and solvent, p = share of its feasible samples in which ternary NF is best; solute
    pairs without any feasible sample are left out (main robustness figure and SI J).
    '''
    df = V.load_all(suffix)
    df = df[V.feasibility_class(df) != 'infeasible']
    return robustness_decisions(V.decision_robustness(df))


def robustness_shares(rob, pair_ids):
    '''Share (%) of the solute pairs (x solvents) in each decision category, per dataset pair.'''
    shares = rob.groupby('pair')['decision'].value_counts(normalize=True).mul(100).unstack(fill_value=0)
    return shares.reindex(index=pair_ids, columns=[k for k, _, _ in ROBUSTNESS_CATEGORIES], fill_value=0)


def robustness_bars(ax, shares, ylabels=True, min_label=8, fontsize=4.5):
    '''Stacked horizontal bars of the decision categories per dataset pair (shares from robustness_shares).'''
    pair_ids = list(shares.index)
    y = np.arange(len(pair_ids))
    left = np.zeros(len(pair_ids))
    for key, label, color in ROBUSTNESS_CATEGORIES:
        vals = shares[key].fillna(0).to_numpy()
        ax.barh(y, vals, left=left, color=color, label=label, edgecolor='w', linewidth=0.3)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v > min_label:
                ax.text(l + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=fontsize,
                        color='w' if key == 'robust_nf' else 'k')
        left += vals
    ax.set_yticks(y, labels=[V.pair_label_from_id(p) for p in pair_ids])
    ax.tick_params(axis='y', labelleft=ylabels)
    ax.set_ylim(len(pair_ids) - 0.5, -0.5)
    ax.set_xlim(0, 100)


@V.figure('si_j_technology_bars', 'PLOT J: technology and process shares of all product-impurity pairs (full version of the main figure)')
def si_y():
    '''PLOT J: technology bars of all pairs (main_3_technologies shows a subset).'''
    import appdata_figures_main as M
    M.technology_bars(M.TECH_GRID_SI, (18 / 2.54, 12 / 2.54), V.si_path('j', 'technology_bars'))


@V.figure('si_j_robustness', 'PLOT J: decision robustness under input uncertainty, per solvent')
def si_x():
    '''PLOT J: decision robustness (main_robustness) separately for each solvent (at least one technology feasible).'''
    rob = robustness_records()
    pair_ids = [V.pair_id(*dp) for dp in V.DATASET_PAIRS]
    solvents = [s for s in V.SOLVENTS if s in set(rob['solvent'])]
    ncols = 3
    nrows = math.ceil(len(solvents) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(18 / 2.54, 5.2 / 2.54 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for i, (ax, sol) in enumerate(zip(axes, solvents)):
        shares = robustness_shares(rob[rob['solvent'] == sol], pair_ids)
        robustness_bars(ax, shares, ylabels=i % ncols == 0, min_label=10, fontsize=4)
        ax.set_title(V.abbr(sol), fontsize=6, loc='left')
        if i // ncols == nrows - 1:
            ax.set_xlabel('Solute pairs, ≥ 1 feasible (%)')
        print(sol, shares.round(1).to_dict('index'))
    for ax in axes[len(solvents):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=5, frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    V.savefig(fig, V.si_path('j', 'decision_robustness_solvents'), bbox_inches='tight')
    plt.close(fig)
