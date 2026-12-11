'''
Appdata techno-economic analysis (TEA) workflow in one script:

1. TEA per dataset pair and solvent (model.dataset_calculations.ternary_separation_set), with
   ionic solutes removed before the calculation and the recovery metrics added afterwards.
2. Post-processing over all dataset pairs (formerly appdata_stat.py and appdata_national_mapping.py),
   read directly from the per-solvent TEA files (no aggregated files): statistics by solvent and combo /
   by combo, and the national GWP and cost reductions per country. Records with invalid inputs
   (tea_status != 'ok', e.g. non-physical solubilities) are left out of all statistics.

Usage:
    python appdata_tea.py <dset1> <dset2> [n_processes]   # TEA of one pair (e.g. one cluster job per pair)
    python appdata_tea.py all [n_processes]               # TEA of all pairs, then post-processing
    python appdata_tea.py --post                          # post-processing only, from existing TEA results
    python appdata_tea.py <dset1> <dset2> --post          # TEA of one pair, then post-processing

Post-processing always covers all DATASET_PAIRS; pairs or solvents without results are skipped with a warning.
'''
import os
import argparse
import numpy as np
import pandas as pd

from model.feasibility import both_feasible

SOLVENTS = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate',
            'Methyl tetrahydrofuran', 'Toluene', 'Water']
DATASET_PAIRS = [('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
                 ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
                 ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
                 ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')]
# Pairs whose ionic solutes (non-zero total formal charge) are removed by default
IONIC_FILTER_PAIRS = {('fda', 'retro'), ('uspto_p', 'uspto_r')}
SMILES_COLS = ['solute_smiles_1', 'solute_smiles_2']

SEPARATION_TYPE = 'impurity_removal'
MAX_REFERENCE_CONCENTRATION = 10  # mol/m3

INPUT_DIR = 'data/appdata/tea_samples/'
TEA_DIR = 'results_appdata/tea/'
STAT_DIR = 'results_appdata/tea_statistics/'
COUNTRY_INPUT = 'results_appdata/technoeconomic_results_by_country_input.csv'
COUNTRY_OUTPUT = 'results_appdata/technoeconomic_results_by_country{suffix}.csv'

# National mapping constants (same as the TEA, model.dataset_calculations)
COST_MEMBRANE = 500       # USD/m2
CO2EQ_MEMBRANE = 5.357    # kg CO2eq/m2
MEMBRANE_LIFETIME = 8766  # h

TEA_STATUS_OK = 'ok'  # model.dataset_calculations.TEA_STATUS_OK (not imported: no rdkit needed here)

RECOVERY_REF_COL = 'ext_evap_recovery'
RECOVERY_NOVEL_COLS = ['nf_nf_recovery', 'nf_evap_recovery', 'nf_coupled_recovery',
                       'ext_nf_recovery', 'ext_coupled_recovery']


# Defaults of the concentration-step options; other values are tagged in the result file names
CONCENTRATION_DEFAULTS = {'concentration_membrane': 'binary', 'concentration_grid': 'log',
                          'concentration_model': 'branching', 'operation_mode': 'semi-batch'}
CONCENTRATION_TAGS = {('concentration_membrane', 'ternary'): 'ternmem',
                      ('concentration_grid', 'linear'): 'lingrid',
                      ('concentration_model', 'continuous'): 'contconc',
                      ('operation_mode', 'continuous'): 'contop'}


def suffix_for(args):
    tags = [CONCENTRATION_TAGS[(key, getattr(args, key))] for key, default in CONCENTRATION_DEFAULTS.items()
            if getattr(args, key) != default]
    return f'_{args.cratio_0}_to_{args.cratio_target}' + ''.join('_' + tag for tag in tags)


def tea_path(dset1, dset2, solvent, suffix):
    return f'{TEA_DIR}{dset1}_{dset2}_{solvent}{suffix}_results.csv'


# ---------------------------------------------------------------------------------------------
# 1. TEA
# ---------------------------------------------------------------------------------------------

def ionic_mask(df):
    '''True for rows where any solute has a non-zero total formal charge.'''
    from rdkit import Chem  # only needed when filtering

    cache = {}

    def is_ionic(smiles):
        if pd.isna(smiles):
            return False
        if smiles not in cache:
            mol = Chem.MolFromSmiles(smiles)
            cache[smiles] = mol is not None and Chem.GetFormalCharge(mol) != 0
        return cache[smiles]

    mask = pd.Series(False, index=df.index)
    for col in SMILES_COLS:
        mask |= df[col].map(is_ionic)
    return mask


def add_recovery_metrics(df):
    highest_novel_recovery = df[RECOVERY_NOVEL_COLS].max(axis=1, skipna=True)
    df['recovery_increase'] = (highest_novel_recovery - df[RECOVERY_REF_COL]).clip(lower=0)
    df['highest_recovery'] = df[[RECOVERY_REF_COL] + RECOVERY_NOVEL_COLS].max(axis=1, skipna=True)
    # recovery of the best ternary process; no feasible process -> 0
    df['recovery_for_best'] = np.select(
        [df['best_ternary'] == 'nanofiltration', df['best_ternary'] == 'extraction'],
        [df['nf_coupled_recovery'], df['ext_coupled_recovery']],
        default=0.0)
    return df


def run_tea_pair(dset1, dset2, args):
    import model.dataset_calculations

    suffix = suffix_for(args)
    drop_ionic = args.ionic_filter == 'all' or (args.ionic_filter == 'default' and (dset1, dset2) in IONIC_FILTER_PAIRS)
    os.makedirs(TEA_DIR, exist_ok=True)

    for solvent in SOLVENTS:
        input_path = f'{INPUT_DIR}{dset1}_{dset2}_{solvent}.csv'
        results_path = tea_path(dset1, dset2, solvent, suffix)
        if not os.path.exists(input_path):
            print(f'Input file missing, skipping: {input_path}')
            continue

        input_df = pd.read_csv(input_path)
        if drop_ionic:
            mask = ionic_mask(input_df)
            print(f'{dset1}-{dset2} | {solvent}: removed {int(mask.sum())} / {len(input_df)} ionic rows')
            input_df = input_df.loc[~mask]
        if input_df.empty:
            print(f'No rows left, skipping: {input_path}')
            continue

        results_df = model.dataset_calculations.ternary_separation_set(
            input_df, None, args.cratio_0, args.cratio_target, SEPARATION_TYPE,
            max_reference_concentration=MAX_REFERENCE_CONCENTRATION, n_processes=args.n_processes,
            min_feed_concentration=args.min_feed_concentration,
            concentration_membrane=args.concentration_membrane, concentration_grid=args.concentration_grid,
            concentration_model=args.concentration_model, operation_mode=args.operation_mode)
        add_recovery_metrics(results_df).to_csv(results_path, index=False)


# ---------------------------------------------------------------------------------------------
# 2. Post-processing: statistics, national mapping (directly from the per-solvent TEA files)
# ---------------------------------------------------------------------------------------------

def tea_paths(dset1, dset2, suffix, verbose=True):
    '''{solvent: path} of the existing TEA results of a pair.'''
    paths = {}
    for solvent in SOLVENTS:
        path = tea_path(dset1, dset2, solvent, suffix)
        if os.path.exists(path):
            paths[solvent] = path
        elif verbose:
            print(f'TEA results missing, skipping: {path}')
    return paths


def valid_records(df):
    '''
    Records with usable inputs (tea_status 'ok'); records with invalid inputs (tea_status 'infeasible_input: ...',
    e.g. non-physical solubilities) are left out of all statistics. Files without tea_status are kept as they are.
    '''
    if 'tea_status' not in df:
        return df
    return df[df['tea_status'] == TEA_STATUS_OK]


def load_pair(dset1, dset2, suffix, columns=None, valid_only=True):
    '''All solvents of one pair in memory (no aggregated file); columns: wanted columns (None: all).'''
    paths = tea_paths(dset1, dset2, suffix, verbose=False)
    if not paths:
        return None
    usecols = None if columns is None else (lambda c, wanted=set(columns) | {'tea_status'}: c in wanted)
    df = pd.concat([pd.read_csv(p, usecols=usecols, low_memory=False).assign(solvent=s) for s, p in paths.items()],
                   ignore_index=True)
    return valid_records(df) if valid_only else df


def run_statistics(pairs, suffix):
    '''Statistics by solvent and pair and by pair (model.appdata_vis.ternary_statistics, valid records only).'''
    import model.appdata_vis
    os.makedirs(STAT_DIR, exist_ok=True)

    csv_paths, labels = [], []
    for dset1, dset2 in pairs:
        for solvent, path in tea_paths(dset1, dset2, suffix, verbose=False).items():
            csv_paths.append(path)
            labels.append(f'{dset1}_{dset2}_{solvent}')
    model.appdata_vis.ternary_statistics(csv_list=csv_paths, id_list=labels,
                                         output_path=f'{STAT_DIR}statistics_by_solvent_and_combo{suffix}.csv')

    # one entry per pair: the list of its solvent files, concatenated one pair at a time
    csv_lists = [list(tea_paths(dset1, dset2, suffix, verbose=False).values()) for dset1, dset2 in pairs]
    labels = [f'{dset1}_{dset2}' for dset1, dset2 in pairs]
    model.appdata_vis.ternary_statistics(csv_list=csv_lists, id_list=labels,
                                         output_path=f'{STAT_DIR}statistics_by_combo{suffix}.csv')


def national_inputs(df):
    '''Country-independent per-row quantities of the best ternary route.'''
    best = df['best_ternary']
    is_nf = (best == 'nanofiltration').to_numpy()
    is_ext = (best == 'extraction').to_numpy()

    e_elec = np.where(is_nf, df['nf_coupled_nf_energy'], df['ext_coupled_nf_energy'])
    e_heat = np.where(is_nf, df['nf_coupled_evap_energy'], df['ext_coupled_evap_energy'])
    # no feasible ternary route -> no reduction
    e_elec = np.where(is_nf | is_ext, e_elec, np.inf)
    e_heat = np.where(is_nf | is_ext, e_heat, np.inf)
    # membrane area per mol product [m2/mol] from the TEA production rate of the best route
    # (specific_membrane_area = membrane area / production rate [m2 h/mol]; 0: no membrane)
    specific_area = df['specific_membrane_area'].to_numpy(dtype=float)
    with np.errstate(invalid='ignore'):
        area_per_mol = np.where(specific_area == 0, 0.0, specific_area / MEMBRANE_LIFETIME)

    return {'e_heat_ref': df['ext_evap_energy'].to_numpy(), 'e_heat': e_heat, 'e_elec': e_elec,
            'area_per_rate': area_per_mol}


def clipped_reduction(reference, novel):
    '''
    Vectorized model.dataset_calculations.reduction_calculation (the TEA rule): reference 0 -> 0; reference
    infinite (extraction-evaporation infeasible) and novel feasible -> 1; both infinite -> 0; otherwise
    max(0, (reference - novel) / reference). NaN (e.g. missing national prices) -> 0.
    '''
    reference = np.asarray(reference, dtype=float)
    novel = np.asarray(novel, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        red = (reference - novel) / reference
    red = np.clip(np.nan_to_num(red, nan=0, posinf=0, neginf=0), 0, 1)
    red = np.where(np.isposinf(reference), np.where(np.isposinf(novel) | np.isnan(novel), 0.0, 1.0), red)
    return np.where(reference == 0, 0.0, red)


NATIONAL_COLUMNS = ['best_ternary', 'ext_evap_energy', 'nf_coupled_energy', 'nf_coupled_nf_energy', 'nf_coupled_evap_energy',
                    'ext_coupled_nf_energy', 'ext_coupled_evap_energy', 'specific_membrane_area']


def run_national_mapping(pairs, suffix, cratio_0):
    '''
    Country CO2eq / cost reductions (mean over rows within a pair, then over pairs):
      <co2|cost>_reduction_appdata<suffix>       records where NF and extraction are both feasible (model.feasibility)
      <co2|cost>_reduction_appdata<suffix>_all   all valid records (previous convention; kept, not plotted)
    '''
    countries_df = pd.read_csv(COUNTRY_INPUT)
    countries_df = countries_df.loc[:, ~countries_df.columns.str.startswith('Unnamed')]
    frames = [df for df in (load_pair(d1, d2, suffix, NATIONAL_COLUMNS) for d1, d2 in pairs) if df is not None]
    np.seterr(invalid='ignore', divide='ignore')
    for tag, inputs in (('', [national_inputs(df[both_feasible(df)]) for df in frames]),
                        ('_all', [national_inputs(df) for df in frames])):
        co2_red, cost_red = np.zeros(len(countries_df)), np.zeros(len(countries_df))
        for j, country in enumerate(countries_df.itertuples(index=False)):
            # kWh -> J
            cost_heat, cost_elec = country.s_h_usd_kwh / 3.6e6, country.s_e_usd_kwh / 3.6e6
            co2_heat, co2_elec = country.h_kg_co2_eq / 3.6e6, country.e_kg_co2_eq / 3.6e6
            mean_co2, mean_cost = [], []
            for x in inputs:
                # NaN country prices (missing data) propagate to a zero reduction
                co2 = clipped_reduction(co2_heat*x['e_heat_ref'],
                                        co2_heat*x['e_heat'] + co2_elec*x['e_elec'] + CO2EQ_MEMBRANE*x['area_per_rate'])
                cost = clipped_reduction(cost_heat*x['e_heat_ref'],
                                         cost_heat*x['e_heat'] + cost_elec*x['e_elec'] + COST_MEMBRANE*x['area_per_rate'])
                mean_co2.append(np.nan_to_num(co2.mean()) if len(co2) else 0.0)
                mean_cost.append(np.nan_to_num(cost.mean()) if len(cost) else 0.0)
            co2_red[j] = np.mean(mean_co2) if mean_co2 else 0.0
            cost_red[j] = np.mean(mean_cost) if mean_cost else 0.0
        countries_df[f'co2_reduction_appdata{suffix}{tag}'] = co2_red
        countries_df[f'cost_reduction_appdata{suffix}{tag}'] = cost_red
    countries_df.to_csv(COUNTRY_OUTPUT.format(suffix=suffix), index=False)


def run_post(args):
    suffix = suffix_for(args)
    pairs = [(d1, d2) for d1, d2 in DATASET_PAIRS if tea_paths(d1, d2, suffix)]
    if not pairs:
        print('No TEA results found, post-processing skipped.')
        return
    if not args.no_statistics:
        run_statistics(pairs, suffix)
    if not args.no_national:
        run_national_mapping(pairs, suffix, args.cratio_0)


# ---------------------------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('targets', nargs='*',
                        help='"<dset1> <dset2> [n_processes]", "all [n_processes]", or empty with --post')
    parser.add_argument('-n', '--n-processes', type=int, default=None, help='processes for the TEA rows (default 1)')
    parser.add_argument('--post', action='store_true', help='run the post-processing (implied by "all")')
    parser.add_argument('--no-statistics', action='store_true', help='skip the statistics in the post-processing')
    parser.add_argument('--no-national', action='store_true', help='skip the national mapping in the post-processing')
    parser.add_argument('--cratio-0', type=int, default=10)
    parser.add_argument('--cratio-target', type=int, default=100)
    parser.add_argument('--min-feed-concentration', type=float, default=0.0,
                        help='rows with a lower feed concentration [mol/m3] are infeasible (default 0: only zero)')
    parser.add_argument('--concentration-membrane', choices=['binary', 'ternary'],
                        default=CONCENTRATION_DEFAULTS['concentration_membrane'],
                        help='membrane of the NF concentration after the ternary separation: best_membrane_binary '
                             '(highest solute-1 rejection; falls back to the ternary membrane) or the ternary one')
    parser.add_argument('--concentration-grid', choices=['linear', 'log'],
                        default=CONCENTRATION_DEFAULTS['concentration_grid'],
                        help='candidate NF -> evaporation shift concentrations of the coupled processes')
    parser.add_argument('--concentration-model', choices=['branching', 'continuous'],
                        default=CONCENTRATION_DEFAULTS['concentration_model'],
                        help='NF concentration model: branching cascade or continuous tapered train')
    parser.add_argument('--operation-mode', choices=['semi-batch', 'continuous'],
                        default=CONCENTRATION_DEFAULTS['operation_mode'],
                        help='ternary NF -> binary NF concentration: semi-batch (ternary non-stop, binary '
                             'intermittent) or continuous (binary scaled to the ternary outflow)')
    parser.add_argument('--ionic-filter', choices=['default', 'all', 'none'], default='default',
                        help=f'remove ionic solutes: default = only {sorted(IONIC_FILTER_PAIRS)}')
    args = parser.parse_args()

    targets = list(args.targets)
    n_positional = None
    if targets and targets[-1].isdigit():
        n_positional = int(targets.pop())
    if args.n_processes is None:
        args.n_processes = n_positional or 1

    if targets == ['all']:
        args.pairs, args.post = list(DATASET_PAIRS), True
    elif len(targets) == 2:
        args.pairs = [tuple(targets)]
    elif not targets and args.post:
        args.pairs = []
    else:
        parser.error('give "<dset1> <dset2>", "all", or --post')
    return args


if __name__ == '__main__':
    args = parse_args()
    for dset1, dset2 in args.pairs:
        run_tea_pair(dset1, dset2, args)
    if args.post:
        run_post(args)
