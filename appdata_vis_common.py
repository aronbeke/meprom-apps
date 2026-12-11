'''
Shared helpers for the appdata figure scripts (appdata_figures.py runner; figure modules
appdata_figures_main / _si / _extra / _pareto / _similarity.py) and the figure registry.

Uncertainty convention
----------------------
The TEA input generator draws N_SAMPLES parameter samples (rejection, solubility, partition;
column `sample_idx`) for every product-impurity pair (`pair_idx`). Every sample_idx therefore forms
one complete replicate dataset. A reported metric (mean energy reduction, technology share, ...) is
computed separately on each replicate dataset and given as

    mean ± SD over replicates (ddof = 1)

i.e. the uncertainty of the dataset-level result that is propagated from the model inputs. The
spread of single-pair predictions is much larger and is shown separately (decision robustness).

Main entry points
-----------------
load_all(suffix, pairs, solvents, columns)   all TEA rows in one frame (valid records only, valid_only=False: all)
read_tea(path)                                one TEA file, valid records only (records with tea_status != 'ok' left out)
replicate_table(df, group_cols)              per-group metrics, mean and SD over replicates
uncertainty_statistics(suffix, level)        cached replicate_table per pair / per pair and solvent
pm(mean, sd)                                  '44.5 ± 0.4' formatting
impurity_classes(df)                          genotoxic / catalyst class labels (multi-label exploded)
national_reductions(suffix)                   country GWP / cost reductions, mean and SD over replicates

Feasibility convention (model.feasibility)
------------------------------------------
Only valid records are analysed (invalid inputs are never part of any statistic or figure). Reductions and
technology shares are averaged over the records where NF and extraction are BOTH feasible; the shares of the
feasibility classes (both / only NF / only extraction / infeasible, % of valid records) are reported separately
(share_<class> in the replicate statistics).
'''
import os
import numpy as np
import pandas as pd
import matplotlib as mpl

from model.feasibility import (FEASIBILITY_CLASSES, FEASIBILITY_LABELS, FEASIBILITY_COLUMNS, feasibility_class,
                               both_feasible, feasibility_shares)

TEA_SUFFIX = '_10_to_100'
TEA_DIR = 'results_appdata/tea/'
OPTI_DIR = 'results_appdata/tea_opti/'
STAT_DIR = 'results_appdata/tea_statistics/'

SOLVENTS = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate',
            'Methyl tetrahydrofuran', 'Toluene', 'Water']
SOLVENT_ABBR = {'Dimethyl formamide': 'DMF', 'Methyl tetrahydrofuran': 'MeTHF'}

DATASET_PAIRS = [('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
                 ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
                 ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
                 ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')]

DATASET_NAMES = {
    'fda': 'FDA', 'genotoxic': 'Genotoxic', 'retro': 'FDA-Retrosynthetics', 'fda_i': 'FDA Reaction impurities',
    'catalyst': 'Catalyst', 'coconut': 'COCONUT (Natural Products)', 'pollutants': 'Micropollutants',
    'surfs': 'Surfactants', 'ppps': 'Plant Protection Products', 'pigs': 'Pigments',
    'uspto_p': 'USPTO Products', 'uspto_r': 'USPTO Reactants', 'uspto_i': 'USPTO Reaction impurities'}

# Application-case labels of the figures (SI; manuscript naming)
DATASET_LABELS = {
    'fda': 'API-P', 'retro': 'API-R', 'fda_i': 'API-I',
    'uspto_p': 'Synthetic-P', 'uspto_r': 'Synthetic-R', 'uspto_i': 'Synthetic-I',
    'coconut': 'Naturals', 'pigs': 'Pigments', 'pollutants': 'Micropollutants', 'genotoxic': 'Genotoxins',
    'surfs': 'Surfactants', 'ppps': 'PPPs', 'catalyst': 'Organocatalysts'}
_PAIR_FROM_ID = {f'{a}_{b}': (a, b) for a, b in DATASET_PAIRS}


def dset_label(dset):
    '''Figure label of a dataset key ('fda' -> 'API-P').'''
    return DATASET_LABELS.get(dset, dset)


def pair_label(dset1, dset2, sep=' / '):
    '''Figure label of a product-impurity pair ('fda', 'genotoxic' -> 'API-P / Genotoxins').'''
    return f'{dset_label(dset1)}{sep}{dset_label(dset2)}'


def pair_label_from_id(pair, sep=' / '):
    '''Figure label of a pair id as written by pair_id ('uspto_p_uspto_r' -> 'Synthetic-P / Synthetic-R').'''
    return pair_label(*_PAIR_FROM_ID[pair], sep=sep) if pair in _PAIR_FROM_ID else pair


COUNTRIES = ['EUR', 'USA', 'IND', 'CHN']

# Technology categories as in model.appdata_vis.ternary_statistics (best ternary - best concentration)
TECH_CATEGORIES = {
    'cnf_cnf': 'nanofiltration-nanofiltration', 'cnf_eva': 'nanofiltration-evaporation',
    'cnf_coupled': 'nanofiltration-coupled', 'cnf_non': 'nanofiltration-none',
    'ext_cnf': 'extraction-nanofiltration', 'ext_eva': 'extraction-evaporation',
    'ext_coupled': 'extraction-coupled', 'ext_non': 'extraction-none',
}
TECH_ORDER = list(TECH_CATEGORIES)  # technology shares: among the records where both technologies are feasible

MEMBRANES = ['GMT-oNF-2', 'DM150', 'DM300', 'SS336', 'PMS600', 'NF270', 'NF90', 'DM500', 'PBI']

# Impurity classes of the new catalyst / genotoxic sampling
CLASS_COLUMNS = {'genotoxic': 'genotoxicity_class', 'catalyst': 'catalyst_label_selected'}
CLASS_LABELS = {
    # genotoxic (SMARTS structural alerts); split by match basis in impurity_classes ('(known)' / '(alert)')
    'alkyl_halide': 'Alkyl halide', 'aromatic_amine': 'Aromatic amine', 'boronic_acid': 'Boronic acid',
    'epoxide': 'Epoxide', 'hydrazine': 'Hydrazine',
    'hydrazine_candidate': 'Hydrazide',   # [NX3][NX3] without the 'hydrazine' match: N-acyl hydrazines (impurity_classes)
    'sulfonate_ester': 'Sulfonate ester', 'tempo_candidate': 'TEMPO candidate',
    'other': 'Other',  # exact match to a listed genotoxin without a SMARTS alert (always 'known')
    # catalyst (organocatalyst motifs)
    'quinidine': 'Cinchona (quinidine)', 'squaramide': 'Squaramide', 'thiosquaramide': 'Thiosquaramide',
    'proline': 'Proline', 'secondary_amine': 'Secondary amine', 'cyclic_secondary_amine': 'Cyclic sec. amine',
    'tertiary_amine': 'Tertiary amine', 'thiourea': 'Thiourea', 'urea': 'Urea', 'imidazole_ring': 'Imidazole',
    'sulfonamide': 'Sulfonamide', 'phosphoric_acid_aryl': 'Aryl phosphoric acid', 'binol': 'BINOL',
    # catalysts without a scaffold match (all from the Mannich set): class of the Mannich dataset (MANNICH_FILE)
    'mannich_amino_acid': 'Amino acid', 'mannich_ammonium_betaine': 'Ammonium betaine',
    'mannich_phosphoric_acid': 'Phosphoric acid (other)', 'mannich_other': 'Other (Mannich)',
    'unlabelled': 'Unlabelled',
}
# Second labelling of the catalysts without a scaffold label: organocatalyst_class of the Mannich dataset
MANNICH_FILE = 'data/appdata/external_data/mannich_dataset_labelled.csv'


def mannich_classes():
    '''Catalyst SMILES -> 'mannich_<organocatalyst_class>' for the Mannich catalysts without a scaffold label.'''
    m = pd.read_csv(MANNICH_FILE, usecols=['organocatalyst', 'organocatalyst_class', 'catalyst_label_selected'])
    m = m[m['catalyst_label_selected'].isna()].dropna(subset=['organocatalyst', 'organocatalyst_class'])
    return ('mannich_' + m.drop_duplicates('organocatalyst').set_index('organocatalyst')['organocatalyst_class']).to_dict()

# API-P (FDA) structure classes (apis, class_energy_reduction): one class per API, first match in this order
# (specific classes before generic motifs); value = SMARTS patterns, 'macrolide' = lactone in a ring of >= 12 atoms
API_CLASSES = {
    'Macrolide': ['macrolide'],
    'Peptide': ['[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)[NX3][CX4][CX3](=O)'],   # >= 3 amide-linked residues
    'β-Lactam': ['O=C1NCC1'],
    'Steroid/alkaloid': ['C12CCCCC1C3C(C(CCC4)C4CC3)CC2',             # steroid
                         'c12c(cccc1)C[C@H]3NCC[C@]24[C@H]3CCCC4',     # morphinan
                         'CN1[C@@H]2CCC[C@H]1CC2'],                    # tropane
    'Glycoside/nucleoside': ['c1ncc2nc[nH0]c2n1',                      # purine / nucleoside
                             'O=C(NC(N1)=O)C2=C1N=CN2',                # xanthine
                             '[OX2;R][CX4;R]([OX2])[CX4;R]([OX2H])'],  # sugar ring
    'Quinoline': ['c1(nccc2)c2cccc1'],                                 # incl. fluoroquinolones
    'β-Blocker': ['cOCC(O)CN'],                                        # aryloxypropanolamine
    'Azole': ['[$(c1ncn[c,n]1),$(c1nc[nH0]c1),$(n1cncn1)]', 'c1nc2ccccc2[nH0,nH]1'],   # incl. benzimidazole
    'Sulfonamide': ['S(=O)(=O)N'],
    'Piperazine': ['N1CCNCC1'],
}
_API_CLASS_CACHE = {}


def api_class(smiles):
    '''API class of an API-P SMILES (API_CLASSES; None if no class matches or the SMILES is invalid).'''
    if smiles in _API_CLASS_CACHE:
        return _API_CLASS_CACHE[smiles]
    from rdkit import Chem
    if not _API_CLASS_CACHE.get('_queries'):
        lac = Chem.MolFromSmarts('[#6;R][CX3;R](=O)[OX2;R][#6;R]')

        def macrolide(mol):
            rings = mol.GetRingInfo().AtomRings()
            return any(any(mt[1] in r and mt[3] in r and len(r) >= 12 for r in rings) for mt in mol.GetSubstructMatches(lac))
        _API_CLASS_CACHE['_queries'] = {
            lab: [macrolide if p == 'macrolide' else (lambda q: (lambda m: m.HasSubstructMatch(q)))(Chem.MolFromSmarts(p))
                  for p in pats] for lab, pats in API_CLASSES.items()}
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    out = None if mol is None else next((lab for lab, fs in _API_CLASS_CACHE['_queries'].items() if any(f(mol) for f in fs)), None)
    _API_CLASS_CACHE[smiles] = out
    return out


# Columns needed by the statistics (only those present in a file are read)
STAT_COLUMNS = [
    'pair_idx', 'sample_idx', 'solvent', 'similarity', 'similarity_level', 'solute_smiles_1', 'solute_smiles_2',
    'solute_rejection_1', 'solute_rejection_2', 'membrane', 'best_ternary', 'best_configuration',
    'energy_reduction', 'recovery_increase', 'highest_recovery', 'recovery_for_best',
    'tnf_solvent_consumption', 'ext_solvent_consumption',
    'nf_coupled_energy', 'nf_coupled_recovery', 'ext_coupled_recovery', 'ext_evap_energy',
    'genotoxicity_class', 'catalyst_label_selected', 'match_basis',
] + [f'{c}_{k}_reduction' for k in ('gwp', 'cost') for c in COUNTRIES]

# Columns of the national mapping (appdata_tea.national_inputs)
NATIONAL_COLUMNS = ['sample_idx', 'best_ternary', 'ext_evap_energy', 'nf_coupled_energy', 'nf_coupled_nf_energy', 'nf_coupled_evap_energy',
                    'ext_coupled_nf_energy', 'ext_coupled_evap_energy', 'specific_membrane_area']

# Colour scheme of the main figures: Okabe-Ito colour-blind-safe palette (Wong, Nature Methods 8, 441 (2011),
# recommended in the Nature figure guidelines) for categories, viridis for every sequential scale.
OKABE_ITO = {'black': '#000000', 'orange': '#E69F00', 'sky_blue': '#56B4E9', 'bluish_green': '#009E73',
             'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00', 'reddish_purple': '#CC79A7'}
GREY = '#BBBBBB'
CATEGORICAL = [OKABE_ITO[k] for k in ('blue', 'orange', 'bluish_green', 'reddish_purple', 'sky_blue', 'vermillion',
                                      'yellow', 'black')]
SEQ_CMAP = 'viridis'
TECH_COLORS = {'nanofiltration': OKABE_ITO['blue'], 'extraction': OKABE_ITO['orange'], 'none': GREY}
SIMILARITY_COLORS = {'low': OKABE_ITO['yellow'], 'average': OKABE_ITO['bluish_green'], 'high': OKABE_ITO['blue']}
# 9 solvents: Okabe-Ito without black + Tol wine / olive (all distinguishable; black is kept for totals)
SOLVENT_COLORS = dict(zip(SOLVENTS, [OKABE_ITO[k] for k in ('blue', 'orange', 'bluish_green', 'reddish_purple',
                                                             'sky_blue', 'vermillion', 'yellow')] + ['#882255', '#999933']))
DSET1_COLORS = {'fda': OKABE_ITO['reddish_purple'], 'uspto_p': OKABE_ITO['bluish_green'],
                'coconut': OKABE_ITO['vermillion'], 'pigs': OKABE_ITO['sky_blue']}
# API classes (API_CLASSES): # Okabe-Ito without black + Tol wine / olive / indigo
API_CLASS_COLORS = dict(zip(API_CLASSES, [OKABE_ITO['reddish_purple'], OKABE_ITO['vermillion'], OKABE_ITO['sky_blue'],
                                          OKABE_ITO['blue'], OKABE_ITO['yellow'], OKABE_ITO['bluish_green'], '#332288',
                                          '#882255', '#999933', OKABE_ITO['orange']]))


def categorical(n):
    '''n categorical colours: Okabe-Ito first, then the same colours lightened (for n > 8).'''
    import matplotlib.colors as mcolors
    out = []
    for i in range(n):
        base = np.array(mcolors.to_rgb(CATEGORICAL[i % len(CATEGORICAL)]))
        out.append(tuple(base + (1 - base) * 0.5 * (i // len(CATEGORICAL))))
    return out


def categorical_styles(n):
    '''(colour, linestyle) pairs for n series: Okabe-Ito colours, linestyle changes after every 8.'''
    styles = ['-', '--', ':', '-.']
    return [(CATEGORICAL[i % len(CATEGORICAL)], styles[(i // len(CATEGORICAL)) % len(styles)]) for i in range(n)]


# ---------------------------------------------------------------------------------------------
# Style and formatting
# ---------------------------------------------------------------------------------------------

def apply_style(font_size=6):
    mpl.rcParams['svg.fonttype'] = 'none'
    mpl.rcParams.update({'font.size': font_size})


def abbr(solvent):
    return SOLVENT_ABBR.get(solvent, solvent)


def pair_id(dset1, dset2):
    return f'{dset1}_{dset2}'


def pm(mean, sd, fmt='{:.1f}'):
    '''"mean ± sd" with the same format for both; NaN sd (single replicate) -> mean only.'''
    if mean is None or not np.isfinite(mean):
        return 'n/a'
    if sd is None or not np.isfinite(sd):
        return fmt.format(mean)
    return f'{fmt.format(mean)} ± {fmt.format(sd)}'


def set_axes_height(fig, height_cm):
    '''
    Resize the figure height so that its (single row of) axes get a drawing area of height_cm; the margins above and
    below (labels, titles) are kept in absolute size. Call after tight_layout / manual positioning, before savefig.
    '''
    W, H = fig.get_size_inches()
    pos = [a.get_position() for a in fig.axes]
    y0, y1 = min(p.y0 for p in pos), max(p.y1 for p in pos)
    bottom, top, h = y0 * H, (1 - y1) * H, height_cm / 2.54
    H_new = bottom + top + h
    for a, p in zip(fig.axes, pos):
        r0, r1 = (p.y0 - y0) / (y1 - y0), (p.y1 - y0) / (y1 - y0)
        a.set_position([p.x0, (bottom + r0 * h) / H_new, p.width, (r1 - r0) * h / H_new])
    fig.set_size_inches(W, H_new)


def stack_axes_heights(fig, rows, gap_cm=0.15):
    '''
    Like set_axes_height for vertically stacked rows: rows = [(axes, height_cm), ...] from top to bottom (axes: list,
    twin axes included). Margins above the top row and below the bottom row are kept in absolute size; the figure
    height follows. Call after tight_layout, before savefig.
    '''
    W, H = fig.get_size_inches()
    top = (1 - max(a.get_position().y1 for a in rows[0][0])) * H
    bottom = min(a.get_position().y0 for a in rows[-1][0]) * H
    gap = gap_cm / 2.54
    H_new = top + bottom + sum(h for _, h in rows) / 2.54 + gap * (len(rows) - 1)
    y = H_new - top
    for axes, h in rows:
        y -= h / 2.54
        for a in axes:
            p = a.get_position()
            a.set_position([p.x0, y / H_new, p.width, h / 2.54 / H_new])
        y -= gap
    fig.set_size_inches(W, H_new)


def savefig(fig, path_no_ext, dpi=300, svg_dpi=None, **kw):
    '''png at dpi; svg vector, rasterized artists (rasterized=True) at svg_dpi (default: matplotlib's).'''
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)
    fig.savefig(path_no_ext + '.png', dpi=dpi, **kw)
    fig.savefig(path_no_ext + '.svg', **({'dpi': svg_dpi} if svg_dpi else {}), **kw)


# ---------------------------------------------------------------------------------------------
# Figure registry (appdata_figures.py)
# ---------------------------------------------------------------------------------------------

# Output root of the figures: figures_appdata/ for the default ratio (TEA_SUFFIX), figures_appdata<suffix>/
# otherwise (set by appdata_figures.run / set_suffix); figure modules write to f'{V.FIG_DIR}...'
FIG_DIR = 'figures_appdata/'
DEFAULT_FIG_DIR = 'figures_appdata/'
# main-figure folders (figure groups of the manuscript)
MAIN_FOLDERS = ['main_plot_sampling_and_rejection', 'main_plot_technology_selection', 'main_plot_energy',
                'main_plot_sustainability', 'main_plot_chemical_categories', 'main_plot_optimization']

# SI categories (folder si_plot_<letter>, files si<letter>_<name>), lettered in the order of the sections of the work:
#   1 data and sampling | 2 rejection model, rejection selectivity, membrane selection | 3 TEA sampling, feasibility,
#   technology selection, energy | 4 sustainability (GWP, OPEX, TAC, abatement, solvent consumption) |
#   5 chemical categories | 6 optimization, Pareto case study | 7 miscellaneous.
# Within a section: figures with multiple instances (per dataset pair, per dataset, ...) get their own letter, the
# single-instance figures of the section share one common letter (listed last in the section).
SI_CATEGORIES = {
    'a': (1, 'Sampled solutes per dataset (MW, density, logP)'),
    'b': (1, 'Data and sampling: chemical space, similarity measures'),
    'c': (2, 'Best-membrane frequency per solvent, per dataset pair'),
    'd': (2, 'Rejection model: training, test and hold-out validation'),
    'e': (2, 'Rejection selectivity and membrane selection'),
    'f': (3, 'Technology frequencies and energy reduction vs similarity, per dataset pair'),
    'g': (3, 'Energy reduction by solvent and similarity level, per dataset pair'),
    'h': (3, 'TEA heatmaps per dataset pair and solvent (energy, recovery, solvent, technology)'),
    'i': (3, 'Solvent exchange: evaporative vs NF'),
    'j': (3, 'Feasibility, technology selection and decision robustness'),
    'k': (4, 'GWP reduction by solvent and similarity level, per dataset pair'),
    'l': (4, 'OPEX reduction by solvent and similarity level, per dataset pair'),
    'm': (4, 'Sustainability heatmaps per dataset pair and solvent (GWP, OPEX, TAC per region)'),
    'n': (4, 'Sustainability: solvent consumption, CAPEX/TAC, abatement cost, decarbonization'),
    'o': (5, 'Impurity classes per solvent, per dataset pair'),
    'p': (5, 'Chemical categories'),
    'q': (6, 'Optimization screening and Pareto case study'),
}


def si_path(letter, name):
    '''Output path (no extension) of an SI figure: figures_appdata/si_plot_<letter>/si<letter>_<name>.'''
    assert letter in SI_CATEGORIES, f'unknown SI category {letter!r}'
    d = f'{FIG_DIR}si_plot_{letter}'
    os.makedirs(d, exist_ok=True)
    return f'{d}/si{letter}_{name}'

# key -> {'func', 'module', 'group', 'description'}; filled by @figure in the figure modules
FIGURE_REGISTRY = {}


def figure(key, description=''):
    '''Registers a figure function under key (group = prefix before the first underscore).'''
    def register(func):
        if key in FIGURE_REGISTRY and FIGURE_REGISTRY[key]['func'].__module__ != func.__module__:
            raise ValueError(f'figure key {key!r} registered twice')
        FIGURE_REGISTRY[key] = {'func': func, 'module': func.__module__, 'group': key.split('_')[0],
                                'description': description}
        func.figure_key = key
        return func
    return register


def fig_dir_for(suffix):
    return DEFAULT_FIG_DIR if suffix == TEA_SUFFIX else DEFAULT_FIG_DIR.rstrip('/') + suffix + '/'


def show(fig=None):
    '''plt.show() / plotly fig.show() only in interactive sessions (notebook, interactive backend), not in scripts.'''
    import matplotlib.pyplot as plt
    backend = mpl.get_backend().lower()
    interactive = 'inline' in backend or 'ipympl' in backend or 'widget' in backend or plt.isinteractive()
    if not interactive:
        return
    if fig is not None and not hasattr(fig, 'savefig'):  # plotly
        fig.show()
    else:
        plt.show()


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def tea_path(dset1, dset2, solvent, suffix=TEA_SUFFIX):
    return f'{TEA_DIR}{dset1}_{dset2}_{solvent}{suffix}_results.csv'


def opti_path(dset1, dset2, solvent, suffix=TEA_SUFFIX):
    return f'{OPTI_DIR}{dset1}_{dset2}_{solvent}{suffix}_results_opti.csv'


TEA_STATUS_OK = 'ok'


def valid_records(df):
    '''
    Records with usable inputs (tea_status 'ok'). Records with invalid inputs (tea_status 'infeasible_input: ...',
    e.g. non-physical solubilities) are left out of all statistics and figures (except the validity figure).
    Frames without tea_status are returned unchanged.
    '''
    if 'tea_status' not in df:
        return df
    return df[df['tea_status'] == TEA_STATUS_OK].reset_index(drop=True)


def read_tea(path, valid_only=True, usecols=None, **kw):
    '''pd.read_csv of a TEA results file, valid records only (valid_only=False: all records).'''
    if usecols is not None and not callable(usecols):
        usecols = list(usecols) + ['tea_status']
        usecols = (lambda c, wanted=set(usecols): c in wanted)
    df = pd.read_csv(path, usecols=usecols, low_memory=False, **kw)
    return valid_records(df) if valid_only else df


def load_tea(dset1, dset2, solvent, suffix=TEA_SUFFIX, columns=None, valid_only=True):
    '''
    One TEA results file. columns: list of wanted columns (missing ones are ignored), None: all.
    valid_only: leave out records with invalid inputs (valid_records).
    '''
    usecols = None if columns is None else list(columns)
    df = read_tea(tea_path(dset1, dset2, solvent, suffix), valid_only=valid_only, usecols=usecols)
    df['solvent'] = solvent
    df['dset1'], df['dset2'], df['pair'] = dset1, dset2, pair_id(dset1, dset2)
    return df


_CACHE = {}


def load_all(suffix=TEA_SUFFIX, pairs=None, solvents=None, columns=STAT_COLUMNS, cache=True, valid_only=True):
    '''
    All TEA rows of the given pairs and solvents in one frame (columns 'pair', 'dset1', 'dset2', 'solvent' added).
    valid_only: leave out records with invalid inputs (valid_records).
    '''
    pairs = DATASET_PAIRS if pairs is None else pairs
    solvents = SOLVENTS if solvents is None else solvents
    key = (suffix, tuple(pairs), tuple(solvents), None if columns is None else tuple(columns), valid_only)
    if cache and key in _CACHE:
        return _CACHE[key]
    dfs = []
    for d1, d2 in pairs:
        for s in solvents:
            if os.path.exists(tea_path(d1, d2, s, suffix)):
                dfs.append(load_tea(d1, d2, s, suffix, columns, valid_only=valid_only))
            else:
                print('TEA results missing, skipped:', tea_path(d1, d2, s, suffix))
    df = pd.concat(dfs, ignore_index=True)
    if cache:
        _CACHE[key] = df
    return df


def load_pair(dset1, dset2, suffix=TEA_SUFFIX, columns=None, solvents=None, valid_only=True):
    '''All solvents of one pair (read directly from the per-solvent TEA files).'''
    return load_all(suffix, [(dset1, dset2)], solvents, columns, cache=False, valid_only=valid_only)


def cache_is_current(path, suffix=TEA_SUFFIX):
    '''True if the cached statistics file exists and is newer than every TEA results file of the suffix.'''
    if not os.path.exists(path):
        return False
    tea_files = [tea_path(d1, d2, s, suffix) for d1, d2 in DATASET_PAIRS for s in SOLVENTS]
    newest = max((os.path.getmtime(f) for f in tea_files if os.path.exists(f)), default=0)
    return os.path.getmtime(path) >= newest


# ---------------------------------------------------------------------------------------------
# Row-level derived quantities
# ---------------------------------------------------------------------------------------------

def log_rejection_selectivity(df):
    '''log10 max((1-R1)/(1-R2), (1-R2)/(1-R1)); NaN where a rejection is 1.'''
    r1, r2 = df['solute_rejection_1'].astype(float), df['solute_rejection_2'].astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        sel = np.maximum((1 - r1) / (1 - r2), (1 - r2) / (1 - r1))
        out = np.log10(sel)
    out[(r1 >= 1) | (r2 >= 1)] = np.nan
    return out


def tech_category(df):
    '''Technology category per row (keys of TECH_CATEGORIES, 'infeasible', or 'other').'''
    cat = pd.Series('other', index=df.index)
    for key, config in TECH_CATEGORIES.items():
        ternary = 'nanofiltration' if key.startswith('cnf') else 'extraction'
        cat[(df['best_configuration'] == config) & (df['best_ternary'] == ternary)] = key
    cat[df['best_ternary'] == 'none'] = 'infeasible'
    return cat


def solvent_consumption_reduction(df):
    '''
    Relative reduction of the solvent consumption [m3/mol product] of the energetically best ternary route
    against extraction, analogous to energy_reduction: TNF consumes dilution solvent, extraction the
    extractor; extraction best -> 0, NF best with infeasible extraction -> 1, increases clipped to 0.
    '''
    ref = df['ext_solvent_consumption'].astype(float).to_numpy()
    tnf = df['tnf_solvent_consumption'].astype(float).to_numpy()
    nf_best = (df['best_ternary'] == 'nanofiltration').to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        red = (ref - tnf) / ref
    red = np.where(np.isinf(ref) & np.isfinite(tnf), 1.0, red)
    red = np.nan_to_num(red, nan=0.0, posinf=0.0, neginf=0.0)
    red = np.clip(red, 0, 1)
    return pd.Series(np.where(nf_best, red, 0.0), index=df.index)


def solvent_consumption_increase(df):
    '''True for NF-best rows whose TNF solvent consumption exceeds the extraction one (trade-off cases).'''
    nf_best = df['best_ternary'] == 'nanofiltration'
    return nf_best & (df['tnf_solvent_consumption'].astype(float) > df['ext_solvent_consumption'].astype(float))


# Genotoxin match basis (match_basis of the genotoxic samples): exact match to a curated (listed) genotoxin, or a
# structural alert (SMARTS) only. Shown as separate classes, e.g. 'Epoxide (known)' and 'Epoxide (alert)'.
GENOTOXIN_MATCH_LABELS = {'known': 'known', 'alert': 'alert'}


def genotoxin_match(match_basis):
    '''known (exact curated-genotoxin match, also if a SMARTS alert fires) / alert (SMARTS alert only).'''
    return np.where(match_basis.astype(str).str.contains('exact'), 'known', 'alert')


def impurity_classes(df, unlabelled='unlabelled'):
    '''
    Rows of the X-genotoxic / X-catalyst pairs with an 'impurity_class' column. Multi-label genotoxic
    classes ('alkyl_halide;aromatic_amine') are exploded: such a pair counts in every class it carries.
    An impurity labelled both 'hydrazine' and 'hydrazine_candidate' counts as hydrazine only; the remaining
    candidates are N-acyl hydrazines ('Hydrazide').
    Genotoxic classes are split by match basis (column 'genotoxin_match': known / alert, see genotoxin_match);
    the label carries it, e.g. 'Epoxide (known)', 'Epoxide (alert)'.
    Catalysts carry one selected label; rows without one (no scaffold match, all from the Mannich set) get the
    organocatalyst_class of the Mannich dataset ('mannich_<class>', mannich_classes); remaining ones `unlabelled`.
    '''
    out = []
    for dset2, col in CLASS_COLUMNS.items():
        sub = df[df['dset2'] == dset2]
        if sub.empty:
            continue
        if col not in sub:
            raise KeyError(f'{col} missing: load the TEA files with this column')
        if dset2 == 'catalyst':   # no scaffold label: class of the Mannich dataset (second labelling)
            sub = sub.assign(**{col: sub[col].fillna(sub['solute_smiles_2'].map(mannich_classes()))})
        labels = sub[col].fillna(unlabelled).astype(str).str.split(';')
        if dset2 == 'genotoxic':   # 'hydrazine_candidate' (any N-N) is a superset of 'hydrazine': one class per impurity
            labels = labels.apply(lambda l: [x for x in l if x != 'hydrazine_candidate'] if 'hydrazine' in l else l)
        sub = sub.assign(impurity_class=labels).explode('impurity_class')
        out.append(sub)
    res = pd.concat(out)
    res['impurity_label'] = res['impurity_class'].map(CLASS_LABELS).fillna(res['impurity_class'])
    geno = res['dset2'] == 'genotoxic'
    if geno.any():
        if 'match_basis' not in res:
            raise KeyError('match_basis missing: load the TEA files with this column')
        res['genotoxin_match'] = pd.Series(np.nan, index=res.index, dtype=object)
        res.loc[geno, 'genotoxin_match'] = genotoxin_match(res.loc[geno, 'match_basis'])
        res.loc[geno, 'impurity_label'] = (res.loc[geno, 'impurity_label'] + ' ('
                                           + res.loc[geno, 'genotoxin_match'].map(GENOTOXIN_MATCH_LABELS) + ')')
    return res


# ---------------------------------------------------------------------------------------------
# Replicate statistics
# ---------------------------------------------------------------------------------------------

def _comparison_metrics(df):
    '''Reductions, technology shares and recoveries of a set of records (all values in %).'''
    m = {'avg_e_win': 100 * df['energy_reduction'].mean()}
    cats = tech_category(df).value_counts(normalize=True) * 100
    for c in TECH_ORDER:
        m[c] = cats.get(c, 0.0)
    m['ternary_cnf'] = sum(m[c] for c in TECH_ORDER if c.startswith('cnf'))
    m['extraction'] = sum(m[c] for c in TECH_ORDER if c.startswith('ext'))
    m['binary_cnf'] = m['cnf_cnf'] + m['ext_cnf']
    m['coupled'] = m['cnf_coupled'] + m['ext_coupled']
    m['nf_anywhere'] = m['ternary_cnf'] + m['ext_cnf'] + m['ext_coupled']
    if {'nf_coupled_recovery', 'ext_coupled_recovery'} <= set(df.columns):
        nf, ext = df['best_ternary'] == 'nanofiltration', df['best_ternary'] == 'extraction'
        m['avg_recovery_coupled_tertiary_cnf_cases'] = 100 * df.loc[nf, 'nf_coupled_recovery'].mean() if nf.any() else np.nan
        m['avg_recovery_coupled_extraction_cases'] = (100 * df.loc[ext, 'ext_coupled_recovery'].replace(np.inf, 0).mean()
                                                      if ext.any() else np.nan)
    for col, key in [('recovery_increase', 'avg_recovery_increase'), ('highest_recovery', 'avg_highest_recovery'),
                     ('recovery_for_best', 'avg_recovery_for_best')]:
        if col in df:
            m[key] = 100 * df[col].mean()
    for c in COUNTRIES:
        for k in ('gwp', 'cost'):
            col = f'{c}_{k}_reduction'
            if col in df:
                m[f'mean_{c}_{k}_reduction'] = 100 * df[col].mean()
    if {'tnf_solvent_consumption', 'ext_solvent_consumption'} <= set(df.columns):
        m['avg_solvent_reduction'] = 100 * solvent_consumption_reduction(df).mean()
        n_nf = (df['best_ternary'] == 'nanofiltration').sum()
        m['nf_solvent_increase_share'] = 100 * solvent_consumption_increase(df).sum() / n_nf if n_nf else np.nan
    return m


def replicate_metrics(df):
    '''
    Dataset-level metrics of ONE replicate dataset (all values in %).
      share_<class>      feasibility-class shares of all (valid) records (model.feasibility)
      <metric>           reductions, technology shares, recoveries over the records where NF and extraction are
                         both feasible (feasibility convention, used by the figures)
      <metric>_all       the same over all valid records (previous convention: infeasible extraction counts as a
                         100 % reduction, no feasible route as 0 %); kept in the files, not plotted
      membrane_<name>, median_log_rejsel: all valid records
    '''
    m = {'n_rows': len(df)}
    m.update(feasibility_shares(df))
    both = df[both_feasible(df)]
    m['n_both'] = len(both)
    m.update(_comparison_metrics(both))
    m.update({f'{k}_all': v for k, v in _comparison_metrics(df).items()})
    m['infeasible_all'] = m['share_infeasible']  # former 'inseparable' share (technology categories of all records)
    if 'membrane' in df:
        mem = df['membrane'].value_counts(normalize=True) * 100
        for name in MEMBRANES:
            m[f'membrane_{name}'] = mem.get(name, 0.0)
    if {'solute_rejection_1', 'solute_rejection_2'} <= set(df.columns):
        m['median_log_rejsel'] = np.nanmedian(log_rejection_selectivity(df))
    return pd.Series(m)


def replicate_values(df, group_cols=(), metrics=replicate_metrics):
    '''One row per (group, sample_idx) with the metrics of that replicate dataset.'''
    keys = list(group_cols) + ['sample_idx']
    return df.groupby(keys, sort=False).apply(metrics, include_groups=False).reset_index()


def replicate_table(df, group_cols=(), metrics=replicate_metrics):
    '''Per group: mean over replicates (column <metric>) and SD over replicates (<metric>_sd).'''
    vals = replicate_values(df, group_cols, metrics)
    group_cols = list(group_cols)
    metric_cols = [c for c in vals.columns if c not in group_cols + ['sample_idx']]
    grouped = vals.groupby(group_cols, sort=False)[metric_cols] if group_cols else vals[metric_cols]
    mean = grouped.mean() if group_cols else grouped.mean().to_frame().T
    sd = grouped.std(ddof=1) if group_cols else grouped.std(ddof=1).to_frame().T
    out = mean.join(sd.add_suffix('_sd'))
    out['n_replicates'] = vals.groupby(group_cols, sort=False).size() if group_cols else len(vals)
    return out.reset_index() if group_cols else out.reset_index(drop=True)


def uncertainty_statistics(suffix=TEA_SUFFIX, level='combo', refresh=False):
    '''
    Replicate statistics per pair (level='combo', id = <dset1>_<dset2>) or per pair and solvent
    (level='solvent_and_combo', id = <dset1>_<dset2>_<solvent>). Cached in
    results_appdata/tea_statistics/uncertainty_statistics_by_<level><suffix>.csv (refresh=True rebuilds).
    '''
    path = f'{STAT_DIR}uncertainty_statistics_by_{level}{suffix}.csv'
    path_values = f'{STAT_DIR}uncertainty_replicates_by_{level}{suffix}.csv'
    if cache_is_current(path, suffix) and cache_is_current(path_values, suffix) and not refresh:
        cached = pd.read_csv(path)
        if 'share_both' in cached:  # caches from before the feasibility convention are rebuilt
            return cached
    groups = {'combo': ['pair'], 'solvent_and_combo': ['pair', 'solvent']}
    if level not in groups:
        raise ValueError(level)
    vals = replicate_values(load_all(suffix), groups[level])
    vals['id'] = vals[groups[level]].astype(str).agg('_'.join, axis=1)
    metric_cols = [c for c in vals.columns if c not in groups[level] + ['sample_idx', 'id']]
    g = vals.groupby(groups[level] + ['id'], sort=False)[metric_cols]
    tab = g.mean().join(g.std(ddof=1).add_suffix('_sd'))
    tab['n_replicates'] = g.size()
    tab = tab.reset_index()
    os.makedirs(STAT_DIR, exist_ok=True)
    tab.to_csv(path, index=False)
    vals.to_csv(path_values, index=False)
    return tab


def overall(metric, suffix=TEA_SUFFIX, level='combo', ids=None):
    '''
    (mean, sd) of the unweighted mean of a metric over pairs (level='combo') or pairs and solvents,
    with the SD over replicates.
    '''
    uncertainty_statistics(suffix, level)  # builds / refreshes the cached replicate values if needed
    vals = pd.read_csv(f'{STAT_DIR}uncertainty_replicates_by_{level}{suffix}.csv')
    if ids is not None:
        vals = vals[vals['id'].isin(ids)]
    per_rep = vals.groupby('sample_idx')[metric].mean()
    return float(per_rep.mean()), float(per_rep.std(ddof=1))


def stat_lookup(tab, id_, metric):
    '''(mean, sd) of a metric for one id of an uncertainty_statistics table.'''
    row = tab.loc[tab['id'] == id_]
    if row.empty:
        return np.nan, np.nan
    return float(row[metric].iloc[0]), float(row.get(f'{metric}_sd', pd.Series([np.nan])).iloc[0])


def class_statistics(suffix=TEA_SUFFIX, refresh=False):
    """
    Replicate statistics of the X-genotoxic / X-catalyst pairs per impurity class (all solvents pooled), with
    n_pairs = number of distinct solute pairs in the class. Cached in
    results_appdata/tea_statistics/impurity_class_statistics<suffix>.csv.
    """
    path = f'{STAT_DIR}impurity_class_statistics{suffix}.csv'
    if cache_is_current(path, suffix) and not refresh:
        cached = pd.read_csv(path)
        # older caches (before the genotoxin split / the Mannich second labelling / the hydrazide split) are rebuilt
        if {'genotoxin_match', 'share_both'} <= set(cached.columns) and \
                not cached['impurity_label'].isin(['Unlabelled (Mannich set)']).any() and \
                not cached['impurity_label'].str.startswith('Hydrazine candidate').any():
            return cached
    df = load_all(suffix)
    cls_df = impurity_classes(df[df['dset2'].isin(list(CLASS_COLUMNS))])
    cls_df = cls_df.assign(genotoxin_match=cls_df.get('genotoxin_match', pd.Series(index=cls_df.index, dtype=object))
                           .fillna(''))
    keys = ['dset2', 'dset1', 'impurity_class', 'genotoxin_match', 'impurity_label']
    tab = replicate_table(cls_df, keys)
    n_pairs = (cls_df.drop_duplicates(keys + ['solute_smiles_1', 'solute_smiles_2'])
                     .groupby(keys).size().rename('n_pairs').reset_index())
    tab = tab.merge(n_pairs, on=keys)
    tab.to_csv(path, index=False)
    return tab


def decision_robustness(df):
    '''
    Per product-impurity pair and solvent: share of the parameter samples in which ternary NF is the
    best ternary process (0 ... 1). 0 or 1 -> robust decision, in between -> decision flips.
    '''
    keys = ['pair', 'solvent', 'pair_idx']
    return (df.assign(nf_best=(df['best_ternary'] == 'nanofiltration').astype(float))
              .groupby(keys)['nf_best'].mean().rename('p_nf_best').reset_index())


# ---------------------------------------------------------------------------------------------
# National mapping with replicates (same model as appdata_tea.run_national_mapping)
# ---------------------------------------------------------------------------------------------

def national_reductions(suffix=TEA_SUFFIX, refresh=False):
    '''
    Country CO2eq and cost reductions [%] as in appdata_tea.run_national_mapping (mean over rows within
    a pair, then over pairs), computed per replicate: columns co2_reduction, co2_reduction_sd,
    cost_reduction, cost_reduction_sd. Cached in results_appdata/technoeconomic_results_by_country<suffix>_uncertainty.csv.
    '''
    import appdata_tea as tea
    path = f'results_appdata/technoeconomic_results_by_country{suffix}_uncertainty.csv'
    if cache_is_current(path, suffix) and not refresh:
        cached = pd.read_csv(path)
        if cached.get('records', pd.Series(dtype=str)).eq('both_feasible').all() and 'records' in cached:
            return cached

    countries = pd.read_csv(tea.COUNTRY_INPUT)
    countries = countries.loc[:, ~countries.columns.str.startswith('Unnamed')]
    df_all = load_all(suffix, columns=NATIONAL_COLUMNS)
    # columns <co2|cost>_reduction(_sd): records where NF and extraction are both feasible (figures);
    # <co2|cost>_reduction_all(_sd): all valid records, previous convention (kept, not plotted)
    for tag, df in (('', df_all[both_feasible(df_all)]), ('_all', df_all)):
        reps = sorted(df['sample_idx'].unique())
        inputs = {r: [tea.national_inputs(g) for _, g in df[df['sample_idx'] == r].groupby('pair', sort=False)]
                  for r in reps}
        co2 = np.zeros((len(countries), len(reps)))
        cost = np.zeros_like(co2)
        with np.errstate(invalid='ignore', divide='ignore'):
            for j, c in enumerate(countries.itertuples(index=False)):
                ch, ce = c.h_kg_co2_eq / 3.6e6, c.e_kg_co2_eq / 3.6e6
                sh, se = c.s_h_usd_kwh / 3.6e6, c.s_e_usd_kwh / 3.6e6
                for k, r in enumerate(reps):
                    m_co2, m_cost = [], []
                    for x in inputs[r]:
                        red_co2 = tea.clipped_reduction(ch*x['e_heat_ref'], ch*x['e_heat'] + ce*x['e_elec']
                                                        + tea.CO2EQ_MEMBRANE*x['area_per_rate'])
                        red_cost = tea.clipped_reduction(sh*x['e_heat_ref'], sh*x['e_heat'] + se*x['e_elec']
                                                         + tea.COST_MEMBRANE*x['area_per_rate'])
                        m_co2.append(np.nan_to_num(red_co2.mean()))
                        m_cost.append(np.nan_to_num(red_cost.mean()))
                    co2[j, k], cost[j, k] = np.mean(m_co2), np.mean(m_cost)
        countries[f'co2_reduction{tag}'] = 100 * co2.mean(axis=1)
        countries[f'co2_reduction{tag}_sd'] = 100 * co2.std(axis=1, ddof=1)
        countries[f'cost_reduction{tag}'] = 100 * cost.mean(axis=1)
        countries[f'cost_reduction{tag}_sd'] = 100 * cost.std(axis=1, ddof=1)
    countries['records'] = 'both_feasible'
    countries.to_csv(path, index=False)
    return countries


# ---------------------------------------------------------------------------------------------
# Optimization screening results
# ---------------------------------------------------------------------------------------------

def load_opti(pairs=None, solvents=('Acetonitrile',), suffix=TEA_SUFFIX):
    '''All appdata_opti_screening.py outputs found for the pairs and solvents (columns 'pair', 'solvent' added;
    valid records only: the screened pairs keep all their parameter samples, incl. invalid ones).'''
    pairs = DATASET_PAIRS if pairs is None else pairs
    dfs = []
    for d1, d2 in pairs:
        for s in solvents:
            path = opti_path(d1, d2, s, suffix)
            if os.path.exists(path):
                dfs.append(read_tea(path).assign(pair=pair_id(d1, d2), dset1=d1, dset2=d2, solvent=s))
    if not dfs:
        raise FileNotFoundError(f'no optimization screening results in {OPTI_DIR}')
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Sustainability layer (appdata_sustainability.py outputs)
# ---------------------------------------------------------------------------------------------

SUS_DIR = 'results_appdata/sustainability/'
REGIONS = ['EUR', 'USA', 'IND', 'CHN']
REGION_LABELS = {'EUR': 'EU', 'USA': 'USA', 'IND': 'India', 'CHN': 'China'}
REGION_COLORS = {'EUR': OKABE_ITO['blue'], 'USA': OKABE_ITO['orange'], 'IND': OKABE_ITO['bluish_green'],
                 'CHN': OKABE_ITO['vermillion']}


def sus_path(dset1, dset2, solvent, suffix=TEA_SUFFIX):
    return f'{SUS_DIR}{dset1}_{dset2}_{solvent}{suffix}_sustainability.csv.gz'


def load_sustainability(suffix=TEA_SUFFIX, pairs=None, solvents=None, columns=None, tea_columns=None):
    '''
    Per-record sustainability results (columns 'pair', 'dset1', 'dset2', 'solvent' added). columns: wanted
    sustainability columns (None: all); tea_columns: TEA result columns joined on (pair_idx, sample_idx).
    '''
    pairs = DATASET_PAIRS if pairs is None else pairs
    solvents = SOLVENTS if solvents is None else solvents
    keep = None if columns is None else set(columns) | {'pair_idx', 'sample_idx'}
    dfs = []
    for d1, d2 in pairs:
        for s in solvents:
            path = sus_path(d1, d2, s, suffix)
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path, usecols=(lambda c: c in keep) if keep else None)
            if tea_columns:
                tea = load_tea(d1, d2, s, suffix, columns=['pair_idx', 'sample_idx'] + list(tea_columns))
                df = df.merge(tea[['pair_idx', 'sample_idx'] + list(tea_columns)], on=['pair_idx', 'sample_idx'],
                              how='inner')  # valid records only
            dfs.append(df.assign(pair=pair_id(d1, d2), dset1=d1, dset2=d2, solvent=s))
    if not dfs:
        raise FileNotFoundError(f'no sustainability results in {SUS_DIR}; run appdata_sustainability.py')
    return pd.concat(dfs, ignore_index=True)


def pair_mean_stats(df, cols, by=()):
    '''
    Replicate statistics as in the TEA statistics: mean over rows within (pair, *by, replicate), then mean
    over pairs; returns mean and SD over replicates (columns <col>, <col>_sd), one row per `by` group.
    '''
    by = list(by)
    per_pair = df.groupby(['pair'] + by + ['sample_idx'])[cols].mean()
    per_rep = per_pair.groupby(level=by + ['sample_idx'] if by else 'sample_idx').mean()
    if by:
        g = per_rep.groupby(level=by)
        return g.mean().join(g.std(ddof=1).add_suffix('_sd'))
    return per_rep.mean().to_frame().T.join(per_rep.std(ddof=1).to_frame().T.add_suffix('_sd'))


def sus_table(name, suffix=TEA_SUFFIX):
    '''Post-processing tables: statistics_overall, statistics_by_combo, statistics_by_solvent_and_combo,
    sustainability_by_country, sensitivity.'''
    return pd.read_csv(f'{SUS_DIR}{name}{suffix}.csv')
