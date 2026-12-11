'''
Extra figures (not in the manuscript).
Converted from the former appdata_vis_tea_extra.ipynb; every figure is a registered function (appdata_figures.py runs them).
'''
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors, Crippen
from scipy.stats import wasserstein_distance
import appdata_vis_common as V

TEA_SUFFIX = V.TEA_SUFFIX  # set by appdata_figures.run

# TEA results to visualise: suffix written by appdata_tea.py from --cratio-0/--cratio-target
# ('_10_to_100' or '_10_to_1000'). Used for the TEA files.

# Shared helpers (appdata_vis_common.py); V.load_all replaces the former results_appdata/tea_aggregated files
EXTRA_COLS = ['sample_idx', 'pair_idx', 'solvent', 'solvent_smiles', 'membrane', 'similarity',
              'solute_smiles_1', 'solute_smiles_2', 'solute_rejection_1', 'solute_rejection_2']

def smiles_to_logp(smiles):
    if pd.isna(smiles):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Crippen.MolLogP(mol)


@V.figure('si_e_polarity', 'PLOT E: polarity, solvent logP vs log rejection selectivity')
def extra_polarity_4():
    '''Polarity 4 [notebook cell 5]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    #Assign colors based on solute_category
    dataset_pairs = [
        ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'),('fda', 'fda_i'),
        ('uspto_p','genotoxic'), ('uspto_p','uspto_r'), ('uspto_p','catalyst'),('uspto_p','uspto_i'),
        ('coconut','pollutants'), ('coconut','surfs'), ('coconut','ppps'),
        ('pigs','pollutants'), ('pigs','surfs'), ('pigs','ppps')
    ]

    membranes = ['GMT-oNF-2', 'DM150', 'DM300', 'DM500', 'SS336', 'PBI']

    # --- Create single figure and axis ---
    fig, ax = plt.subplots(2, 3, figsize=(18 / 2.54, 12 / 2.54), tight_layout=True, sharex=False, sharey=False)
    ax = ax.flatten()

    # === Scatter plot: NPR1 vs NPR2 ===

    for i, membrane in enumerate(membranes):
        dfs = []
        for dset1, dset2 in dataset_pairs:
            # all solvents of the pair (former tea_aggregated file)
            df = V.load_all(TEA_SUFFIX, [(dset1, dset2)], columns=EXTRA_COLS).copy()
            df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1) & (df['membrane'] == membrane)]
            dfs.append(df)
    
        df = pd.concat(dfs, ignore_index=True)
        # Sample 1000 points randomly for plotting if too large
        if len(df) > 1000:
            df = df.sample(n=1000, random_state=42)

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

        # Get logP values

        from rdkit import Chem
        from rdkit.Chem import Crippen

        def smiles_to_logp(smiles):
            if pd.isna(smiles):
                return None
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Crippen.MolLogP(mol)

        df["solute_logP_1"] = df["solute_smiles_1"].apply(smiles_to_logp)
        df["solute_logP_2"] = df["solute_smiles_2"].apply(smiles_to_logp)
        df["solvent_logP"]  = df["solvent_smiles"].apply(smiles_to_logp)
        df["delta_logP"] = np.abs(df["solute_logP_1"] - df["solute_logP_2"])


        solvents = df['solvent'].unique()
        # Drop missing values
        df = df.dropna(subset=['delta_logP','solvent_logP'])

        # Define normalization (set max if you want to clip or fix color range)
        vmin = 0.0
        vmax = 10.0  # you can replace with a manual number

        df_sorted = df.sort_values('log_rejection_selectivity')

        sc = ax[i].scatter(
            df_sorted['solvent_logP'],
            df_sorted['log_rejection_selectivity'],
            alpha=0.5,
            s=15,
            c=df_sorted['delta_logP'],
            cmap='viridis',
            vmin=vmin,
            vmax=vmax,
            edgecolors='none'
        )

        for sol in solvents:
            df_subset = df[(df['solvent'] == sol)]
            sc = ax[i].scatter(
                df_subset['solvent_logP'].mean(),
                df_subset['log_rejection_selectivity'].median(),
                alpha=1,
                s=40,
                c='black',
                edgecolors='none'
            )


        agg_df = (
            df.groupby('solvent')
            .agg(
                solvent_logP_mean=('solvent_logP', 'mean'),
                selectivity_median=('log_rejection_selectivity', 'median')
            )
            .reset_index()
        )
        from scipy.stats import spearmanr

        rho, p_s = spearmanr(
            agg_df['solvent_logP_mean'],
            agg_df['selectivity_median']
        )

        print(f"Spearman r_s = {rho:.3f}, p = {p_s:.3e}")

        # === Labels and formatting ===
        ax[i].set_xlabel("Solvent logP (–)")
        ax[i].set_ylabel("log rejection selectivity (–)")
        ax[i].set_title(f'{membrane}')

        #ax[i].set_xlim(-0.03, 1.03)
        ax[i].set_ylim(-0.05, 1.55)
        from scipy.stats import linregress

        x = agg_df['solvent_logP_mean'].values
        y = agg_df['selectivity_median'].values

        slope, intercept, r_val, p_val, stderr = linregress(x, y)

        x_fit = np.linspace(x.min(), x.max(), 100)
        y_fit = slope * x_fit + intercept

        ax[i].scatter(x, y, s=40, c='black')
        ax[i].plot(x_fit, y_fit, linestyle='--', color='black')

        ax[i].set_xlabel('Mean solvent logP (–)')
        ax[i].set_ylabel('Median log(rejection selectivity) (–)')
        ax[i].text(
            0.05, 0.95,
            f"r = {r_val:.2f}\np = {p_val:.2e}",
            transform=ax[i].transAxes,
            verticalalignment='top',
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none')
        )

    # Create a single ScalarMappable for colorbar
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = cm.ScalarMappable(norm=norm, cmap='viridis')
    sm.set_array([])

    # Add horizontal colorbar under the figure
    # Define colorbar axes: [left, bottom, width, height] in figure coordinates (0–1)
    cbar_ax = fig.add_axes([0.3, -0.1, 0.4, 0.04])  # tweak numbers for position/size

    # Create horizontal colorbar
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('logP difference of solutes (–)')

    # === Save figure ===
    out_path = V.si_path('e', 'polarity4')
    fig.savefig(out_path + '.png', dpi=300, bbox_inches='tight')
    fig.savefig(out_path + '.svg', bbox_inches='tight')
    V.show()


@V.figure('si_p_smarts', 'PLOT P: SMARTS substructure counts, fda-retro / Acetonitrile (printed)')
def extra_smarts():
    '''SMARTS substructure counts, fda-retro / Acetonitrile (printed) [notebook cell 7]'''
    # Load data
    df = V.read_tea(f'results_appdata/tea/fda_retro_Acetonitrile{TEA_SUFFIX}_results.csv')

    # API classes as in apis / class_energy_reduction (V.API_CLASSES, one class per API, first match)
    cls = df['solute_smiles_1'].map({smi: V.api_class(smi) for smi in df['solute_smiles_1'].unique()})
    print(pd.DataFrame({'records': cls.value_counts(), 'unique APIs': df.groupby(cls)['solute_smiles_1'].nunique()})
          .reindex(list(V.API_CLASSES)).fillna(0).astype(int).to_string())
    print(f"no class: {int(cls.isna().sum())} records")

    energy_col = 'nf_coupled_energy'
    recovery_col = 'nf_coupled_recovery'


@V.figure('main_apis', 'API substructure classes: coupled NF energy and recovery (API-P / API-R, Acetonitrile)')
def extra_apis():
    '''API classes [notebook cell 8]'''
    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})

    # Load data
    solvent = 'Acetonitrile'
    df = V.read_tea(f'results_appdata/tea/fda_retro_{solvent}{TEA_SUFFIX}_results.csv')
    #df = V.read_tea(f'results_appdata/tea/fda_fda_i_Acetonitrile{TEA_SUFFIX}_results.csv')

    # API classes (V.API_CLASSES): one class per API
    # 5 colours x 2 markers (circle, square) instead of 10 hues: class i and i + 5 share a colour
    API_COLORS5 = [V.OKABE_ITO[k] for k in ('blue', 'orange', 'bluish_green', 'vermillion', 'reddish_purple')]
    color_map = {c: API_COLORS5[i % 5] for i, c in enumerate(V.API_CLASSES)}
    marker_map = {c: 'o' if i < 5 else 's' for i, c in enumerate(V.API_CLASSES)}
    MARKER_AREA = {'o': 1.0, 's': 0.75}   # equal visual weight of circles and squares
    CLASS_S = 12   # class marker area (pt^2)
    api_class = V.api_class

    smiles_col = 'solute_smiles_1'
    energy_col = 'nf_coupled_energy'
    recovery_col = 'nf_coupled_recovery'
    cls = {s: api_class(s) for s in df[smiles_col].unique()}
    df['solute_class'] = df[smiles_col].map(cls)

    # Invalid cases mask
    gen_invalid_mask = (
        ~np.isfinite(df[energy_col]) |
        (df[recovery_col] == 0)
    )
    ionic_global = df['solute_extractor_solubility_2'].isna()
    invalid_mask = gen_invalid_mask | ionic_global

    print("\nGlobal record counts:")
    print("-" * 40)
    print(f"Total records before screening : {len(df)}")
    print(f"Valid records after screening  : {(~invalid_mask).sum()}")
    print(f"Invalid / removed records      : {invalid_mask.sum()}")

    print("\nPer-class statistics (records):")
    print("-" * 120)
    for lab in color_map:
        class_mask = df['solute_class'] == lab
        n_total = class_mask.sum()
        if n_total == 0:
            continue
        valid_mask = class_mask & (~invalid_mask)
        n_nf_best = (valid_mask & (df['best_ternary'] == 'nanofiltration')).sum()
        print(f"{lab:22s} | cases: {n_total:4d} | unique solutes: {df.loc[class_mask, smiles_col].nunique():4d} | "
              f"valid: {valid_mask.sum():4d} ({100 * valid_mask.sum() / n_total:6.2f}%) | "
              f"NF best: {n_nf_best:4d} ({100 * n_nf_best / n_total:6.2f}%)")

    # -------------------------
    # Global filtering
    # -------------------------
    df_all = df.copy()   # all records (per-pair medians below)
    df = df.loc[~invalid_mask].copy()

    # -------------------------
    # Plot
    # -------------------------
    # one point per solute pair: pairs where ternary NF is best in more than half of their uncertainty samples
    # (as 'NF best in more than half of the samples' in the robustness figure); position = median energy and
    # recovery over the samples in which NF is best (NF-infeasible samples have no NF energy / recovery)
    d = df_all[df_all['solute_extractor_solubility_2'].notna()]   # ionic impurities excluded
    nfb = d['best_ternary'] == 'nanofiltration'
    pairs = d.groupby('pair_idx').agg(solute_smiles_1=('solute_smiles_1', 'first'),
                                      solute_smiles_2=('solute_smiles_2', 'first'), solute_class=('solute_class', 'first'),
                                      n_samples=('sample_idx', 'size'), n_nf_best=('best_ternary', lambda x: (x == 'nanofiltration').sum()))
    g = d[nfb].groupby('pair_idx')
    for col, short in ((energy_col, 'energy'), (recovery_col, 'recovery')):
        pairs[f'{short}_median'] = g[col].median()
        pairs[f'{short}_min'] = g[col].min()
        pairs[f'{short}_max'] = g[col].max()
    pairs = pairs[pairs['n_nf_best'] > pairs['n_samples'] / 2]
    print(f"\nSolute pairs with NF best in > half of the samples: {len(pairs)}")

    def draw(alpha, out_name, alpha_handles=(), alpha_title=None):
        '''alpha: per-pair opacity (Series on pairs.index); alpha_handles: (label, opacity) legend entries.'''
        fig, ax = plt.subplots(figsize=(8.5 / 2.54, 6.6 / 2.54))   # +2 cm width (freed by class_energy_reduction), +1.1 cm height for the legend
        # background: NF-best pairs whose API is in none of the classes; small and opaque mid grey (no opacity
        # coding, so they do not read as 'high spread')
        other = pairs['solute_class'].isna()
        OTHER_KW = dict(color='#D0D0D0', s=1.5)
        ax.scatter(pairs.loc[other, 'energy_median'], pairs.loc[other, 'recovery_median'], edgecolors='none',
                   rasterized=True, zorder=1, **OTHER_KW)
        for name in color_map:
            m = pairs['solute_class'] == name
            if m.sum() == 0:
                continue
            color, marker = color_map[name], marker_map[name]
            rgba = np.array([mpl.colors.to_rgba(color, a_) for a_ in alpha[m]])
            ax.scatter(pairs.loc[m, 'energy_median'], pairs.loc[m, 'recovery_median'], c=rgba, edgecolors='none',
                       s=CLASS_S * MARKER_AREA[marker], marker=marker, rasterized=True, zorder=2)
            print(f"{name:22s} {int(m.sum())} solute pairs")
        plotted = pd.Series(True, index=pairs.index)
        # case studies (docs/reports.md): median with min-max whiskers over the NF-best samples
        # both in black (all ten Okabe-Ito/Tol colours are taken by the classes), told apart by the marker
        CASES = [('Flucloxacillin', 'Cc1onc(-c2c(F)cccc2Cl)c1C(=O)O', 'k', 'x'),
                 ('Thiothixene', 'CN(C)S(=O)(=O)c1ccc2c(c1)/C(=C\\CCN1CCNCC1)c1ccccc1S2', 'k', 'D')]
        case_handles = []
        for label, impurity, color, marker in CASES:
            r = pairs[pairs['solute_smiles_2'] == impurity].iloc[0]
            ax.errorbar(r.energy_median, r.recovery_median,
                        xerr=[[r.energy_median - r.energy_min], [r.energy_max - r.energy_median]],
                        yerr=[[r.recovery_median - r.recovery_min], [r.recovery_max - r.recovery_median]],
                        fmt='none', ecolor=color, elinewidth=0.6, capsize=1.2, zorder=4)
            case_handles.append(ax.scatter(r.energy_median, r.recovery_median, marker=marker, s=18 if marker == 'x' else 10, lw=0.9 if marker == 'x' else 0, color=color,
                                           zorder=5, label=label))
            print(f"case {label}: NF best {r.n_nf_best}/{r.n_samples} | E {r.energy_median:.3g} ({r.energy_min:.3g}-"
                  f"{r.energy_max:.3g}) J/mol | recovery {r.recovery_median:.3f} ({r.recovery_min:.3f}-{r.recovery_max:.3f})")
        ax.set_xlim(5e5, 1e9)
        ax.set_ylim(0.0, 1.0)
        out = (pairs['energy_median'] < 5e5) | (pairs['energy_median'] > 1e9)
        print(f"pairs outside the x range: {int(out.sum())} of {len(pairs)} ({int((out & pairs['solute_class'].notna()).sum())} classified)")
        ax.set_xscale('log')
        ax.set_xlabel('Molar energy demand, coupled NF route (J mol$^{-1}$)')
        ax.set_ylabel('Product recovery, coupled NF route (–)')
        ax.set_title(f"{V.pair_label('fda', 'retro')}, {solvent}, NF best (median)", fontsize=6, pad=47)
        # legend between the title and the axes (inside, it covered points)
        mk = lambda name: plt.Line2D([], [], ls='none', marker=marker_map[name], color=color_map[name], mec='none',
                                     ms=np.sqrt(CLASS_S) * 1.3 * np.sqrt(MARKER_AREA[marker_map[name]]), label=name)
        names = list(color_map)
        cls_handles = [mk(n_) for n_ in names[:5]] + \
                      [plt.Line2D([], [], ls='none', marker='o', ms=1.6, color=OTHER_KW['color'], mec='none', label='Other')] + \
                      [mk(n_) for n_ in names[5:]]   # ncol=2 fills by column: circles + Other | squares
        leg = ax.legend(handles=cls_handles, frameon=False, fontsize=6, handletextpad=0.1,
                        labelspacing=0.2, ncol=2, columnspacing=0.8, loc='lower center', bbox_to_anchor=(0.5, 1.0),
                        borderaxespad=0.2)
        ax.add_artist(leg)
        # case studies: separate legend in the empty lower-left corner
        ax.legend(case_handles, [h.get_label() for h in case_handles], frameon=False, fontsize=6, handletextpad=0.1,
                  labelspacing=0.2, loc='lower left', borderaxespad=0.3)
        if alpha_handles:   # opacity key (upper right)
            ax.add_artist(ax.get_legend())
            ax.legend([plt.Line2D([], [], ls='none', marker='o', ms=np.sqrt(CLASS_S) * 1.3, mec='none', color=mpl.colors.to_rgba('k', a_))
                       for _, a_ in alpha_handles], [lab for lab, _ in alpha_handles], title=alpha_title,
                      title_fontsize=6, frameon=False, fontsize=6, handletextpad=0.1, labelspacing=0.2,
                      loc='upper right', borderaxespad=0.3)
        plt.tight_layout(pad=0.2)
        # drawing area 0.5 cm narrower (left margin kept)
        W_cm, H_cm = (v * 2.54 for v in fig.get_size_inches())
        p = ax.get_position()
        left, right, w = p.x0 * W_cm, (1 - p.x1) * W_cm, p.width * W_cm - 0.5
        fig.set_size_inches((W_cm - 0.5) / 2.54, H_cm / 2.54)
        ax.set_position([left / (W_cm - 0.5), p.y0, w / (W_cm - 0.5), p.height])
        os.makedirs(f"{V.FIG_DIR}main_plot_chemical_categories", exist_ok=True)
        V.savefig(fig, f"{V.FIG_DIR}main_plot_chemical_categories/{out_name}", svg_dpi=600)
        plt.close(fig)
        return plotted

    # opacity by the spread over the NF-best samples: energy in decades (log10 max/min) and recovery (max - min),
    # scaled by fixed references (2 decades, 0.5 recovery = fully uncertain; capped at 1); the larger of the two counts
    E_REF, R_REF = 2.0, 0.5
    e_spread = np.log10(pairs['energy_max'] / pairs['energy_min'])
    r_spread = pairs['recovery_max'] - pairs['recovery_min']
    u = np.maximum((e_spread / E_REF).clip(upper=1), (r_spread / R_REF).clip(upper=1))
    print(f"uncertainty u: median {u.median():.2f}, share u = 1: {(u >= 1).mean():.2f}")
    plotted = draw(1 - 0.85 * u, 'apis', [('Low', 1.0), ('Medium', 1 - 0.85 * 0.5), ('High', 0.15)], 'Spread')

    # plotted solute pairs (medians, min-max over the NF-best samples)
    pairs.loc[plotted].to_csv(f"results_appdata/plotted_pairs_{solvent}.csv")


@V.figure('si_a_sampling', 'PLOT A: sampled solutes per dataset: MW, density, logP')
def extra_sampling():
    '''Sampling per dataset [notebook cell 10]'''
    # Compare molecular weight and logP distributions between two datasets

    mpl.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({"font.size": 6})



    dsets = ['fda', 'coconut', 'pigs', 'uspto_p', 'fda_i', 'uspto_i']
    color_total = V.OKABE_ITO['blue']
    color_sampled = V.OKABE_ITO['orange']

    for dset in dsets:

        # Load data
        if dset == 'uspto_p':
            # Load data
            df_total = pd.read_csv('data/appdata/uspto50k/reactant_product_pairs.csv')
            df_total_col = 'product_smiles'

            df_sampled = pd.read_csv('data/appdata/samples/unique_solutes/uspto_p_unique_solutes.csv')
            df_sampled_col = 'input_solute'

        elif dset == 'fda_i':
            df_total = pd.read_csv('data/appdata/solute_solvent_combinations/fda_solute_solvent_combinations.csv')
            df_total_col = 'input_solute'

            df_sampled = pd.read_csv('data/appdata/tea_samples/fda_fda_i_Acetone.csv')
            df_sampled_col = 'solute_smiles_1'

        elif dset == 'uspto_i':
            df_total = pd.read_csv('data/appdata/uspto50k/reactant_product_pairs.csv')
            df_total_col = 'product_smiles'

            df_sampled = pd.read_csv('data/appdata/tea_samples/uspto_p_uspto_i_Acetone.csv')
            df_sampled_col = 'solute_smiles_1'

        else:
            df_total = pd.read_csv(f'data/appdata/solute_solvent_combinations/{dset}_solute_solvent_combinations.csv')
            df_total_col = 'input_solute'

            df_sampled = pd.read_csv(f'data/appdata/samples/unique_solutes/{dset}_unique_solutes.csv')
            df_sampled_col = 'input_solute'

        def compute_props(smiles_series, mw_max=2000.0):
            mw = []
            logp = []
            for smi in smiles_series.dropna().unique():
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    mw_i = Descriptors.MolWt(mol)
                    if mw_i <= mw_max:
                        mw.append(mw_i)
                        logp.append(Crippen.MolLogP(mol))
            return np.array(mw), np.array(logp)

        mw_total, logp_total = compute_props(df_total[df_total_col])
        mw_sampled, logp_sampled = compute_props(df_sampled[df_sampled_col])

        # Print statistics
        print("Molecular weight (MW):")
        print(f"  Total   : mean = {mw_total.mean():.2f}, sd = {mw_total.std(ddof=1):.2f}")
        print(f"  Sampled : mean = {mw_sampled.mean():.2f}, sd = {mw_sampled.std(ddof=1):.2f}")

        print("\nlogP:")
        print(f"  Total   : mean = {logp_total.mean():.2f}, sd = {logp_total.std(ddof=1):.2f}")
        print(f"  Sampled : mean = {logp_sampled.mean():.2f}, sd = {logp_sampled.std(ddof=1):.2f}")

        from scipy.stats import ks_2samp

        # MW
        ks_mw = ks_2samp(mw_total, mw_sampled)

        # logP
        ks_logp = ks_2samp(logp_total, logp_sampled)

        mw_stats_text = (
            f"Total: μ={mw_total.mean():.1f}, σ={mw_total.std(ddof=1):.1f}\n"
            f"Sampled: μ={mw_sampled.mean():.1f}, σ={mw_sampled.std(ddof=1):.1f}\n"
            f"KS: D={ks_mw.statistic:.3f}, p={ks_mw.pvalue:.1e}"
        )

        logp_stats_text = (
            f"Total: μ={logp_total.mean():.2f}, σ={logp_total.std(ddof=1):.2f}\n"
            f"Sampled: μ={logp_sampled.mean():.2f}, σ={logp_sampled.std(ddof=1):.2f}\n"
            f"KS: D={ks_logp.statistic:.3f}, p={ks_logp.pvalue:.1e}"
        )

        print("Kolmogorov–Smirnov test")
        print(f"MW   : D = {ks_mw.statistic:.3f}, p = {ks_mw.pvalue:.3e}")
        print(f"logP : D = {ks_logp.statistic:.3f}, p = {ks_logp.pvalue:.3e}")
        print('p should be > 0.05 to accept the null hypothesis that the two samples are drawn from the same distribution.')

        fig, axes = plt.subplots(2, 2, figsize=(18/2.45, 12/2.45))

        # Shared bins
        bins_mw = np.linspace(
            min(mw_total.min(), mw_sampled.min()),
            max(mw_total.max(), mw_sampled.max()),
            51
        )

        bins_logp = np.linspace(
            min(logp_total.min(), logp_sampled.min()),
            max(logp_total.max(), logp_sampled.max()),
            51
        )

        # --- (1,1) MW histogram ---
        axes[0, 0].hist(
            mw_total,
            bins=bins_mw,
            density=True,
            histtype="step",
            linewidth=1.2,
            color=color_total,
            label="Total"
        )

        axes[0, 0].hist(
            mw_sampled,
            bins=bins_mw,
            color=color_sampled,
            alpha=0.7,
            density=True,
            label="Sampled"
        )
        axes[0, 0].set_xlabel('Molecular weight (g/mol)')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        #axes[0, 0].set_title('MW distribution')
        axes[0, 0].text(
            0.02, 0.98,
            mw_stats_text,
            transform=axes[0, 0].transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor="white", edgecolor='none', alpha=0.85)
        )

        # --- (1,2) logP histogram ---
        axes[0, 1].hist(
            logp_total,
            bins=bins_logp,
            density=True,
            histtype="step",
            linewidth=1.2,
            color=color_total,
            label="Total"
        )

        axes[0, 1].hist(
            logp_sampled,
            bins=bins_logp,
            color=color_sampled,
            alpha=0.7,
            density=True,
            label="Sampled"
        )
        axes[0, 1].set_xlabel('logP (–)')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].legend()
        #axes[0, 1].set_title('logP distribution')
        axes[0, 1].text(
            0.02, 0.98,
            logp_stats_text,
            transform=axes[0, 1].transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle="round", facecolor="white", edgecolor='none', alpha=0.85)
        )

        # --- ECDF helper ---
        def ecdf(x):
            x = np.sort(x)
            y = np.arange(1, len(x) + 1) / len(x)
            return x, y

        # --- (2,1) MW ECDF ---
        x1, y1 = ecdf(mw_total)
        x2, y2 = ecdf(mw_sampled)
        w_mw = wasserstein_distance(mw_total, mw_sampled)

        axes[1, 0].plot(x1, y1, label='Total', color=color_total)
        axes[1, 0].plot(x2, y2, label='Sampled', color=color_sampled)
        axes[1, 0].set_xlabel('Molecular weight (g/mol)')
        axes[1, 0].set_ylabel('ECDF')
        axes[1, 0].legend()
        #axes[1, 0].set_title('MW ECDF')
        axes[1, 0].text(
            0.05, 0.95,
            f"Wasserstein d = {w_mw:.1f} g/mol",
            transform=axes[1, 0].transAxes,
            verticalalignment='top'
        )

        # --- (2,2) logP ECDF ---
        x1, y1 = ecdf(logp_total)
        x2, y2 = ecdf(logp_sampled)
        w_logp = wasserstein_distance(logp_total, logp_sampled)

        axes[1, 1].plot(x1, y1, label='Total', color=color_total)
        axes[1, 1].plot(x2, y2, label='Sampled', color=color_sampled)
        axes[1, 1].set_xlabel('logP (–)')
        axes[1, 1].set_ylabel('ECDF')
        axes[1, 1].legend()
        #axes[1, 1].set_title('logP ECDF')
        axes[1, 1].text(
            0.05, 0.95,
            f"Wasserstein d = {w_logp:.2f}",
            transform=axes[1, 1].transAxes,
            verticalalignment='top'
        )

        plt.tight_layout()

        p = V.si_path('a', f'sample_{dset}')
        plt.savefig(p + '.png', dpi=400)
        plt.savefig(p + '.svg')

        V.show()
    # “Although the sampled and full solute sets exhibit nearly identical mean molecular weights and logP values, two-sample Kolmogorov–Smirnov tests indicate statistically significant differences (p < 0.05). 
    # This discrepancy is attributed to subtle differences in distributional shape, particularly in the tails, which are not captured by mean and standard deviation alone. 
    #  Given the large size of the full dataset, these differences are statistically but not necessarily practically significant.”
