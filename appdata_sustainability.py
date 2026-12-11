'''
Sustainability post-processing of the TEA results (run after appdata_tea.py; re-run whenever the TEA is
recalculated). Reads results_appdata/tea/, never modifies it.

Per TEA record (model.sustainability, model.capex):
    * CAPEX of the best route and of extraction-evaporation; total annualized cost (TAC = TEA OPEX +
      annualized CAPEX + FCI-related fixed OPEX) and its reduction,
    * CO2 abatement cost with the TEA energy + membrane GWP (OPEX basis and TAC basis),
    * GWP reductions under grid-decarbonization scenarios (TEA heat factor or electrified heat),
    * solvent burdens (GWP of production + incineration, purchase cost): tables only, not propagated.

Outputs (results_appdata/sustainability/):
    <dset1>_<dset2>_<solvent><suffix>_sustainability.csv.gz  per-record values that are not in the TEA results
        (keys pair_idx, sample_idx; join with the TEA file for anything else)
    statistics_overall / _by_combo / _by_solvent_and_combo <suffix>.csv  mean ± SD over the replicates
        (sample_idx) of all reductions (OPEX, energy GWP, TAC, scenarios, and the solvent-incl. table metrics)
        and of the abatement-cost statistics
    sustainability_by_country<suffix>.csv  reductions with national energy prices / GWP factors
    sensitivity<suffix>.csv                TAC reduction for other plant capacities / CAPEX parameters
    parameters<suffix>.json                parameters and input tables of the run

Usage:
    python appdata_sustainability.py all [n_processes]          # all pairs, then post-processing
    python appdata_sustainability.py <dset1> <dset2> [n_proc]   # one pair (no post-processing)
    python appdata_sustainability.py --post                     # post-processing only
Options: --cratio-0 / --cratio-target (TEA suffix, as appdata_tea.py), --suffix (explicit suffix),
         --capacity (kg/year, default model.capex.PLANT_CAPACITY_KG_PER_YEAR).
Methodology: model/sustainability_tea_methodology.md
'''
import argparse
import json
import os
import multiprocessing as mp

import numpy as np
import pandas as pd

from appdata_tea import DATASET_PAIRS, SOLVENTS, tea_path
import model.capex as capex
import model.sustainability as sus
from model.feasibility import feasibility_class

OUT_DIR = 'results_appdata/sustainability/'
PARTIAL_DIR = OUT_DIR + 'partial/'
COUNTRY_INPUT = 'results_appdata/technoeconomic_results_by_country_input.csv'
# sensitivities of the TAC reduction: plant capacity [kg/year] and CAPEX parameters
SENSITIVITIES = {'capacity_1t': {'capacity_kg_per_year': 1_000.0},
                 'capacity_100t': {'capacity_kg_per_year': 100_000.0},
                 'membrane_housing_x3': {'capex_parameters': {'VESSEL_COST': 15_000.0}},
                 'discount_5pct_20y': {'capex_parameters': {'DISCOUNT_RATE': 0.05, 'PLANT_LIFETIME': 20}}}

TEA_COLUMNS = ['pair_idx', 'sample_idx', 'solute_mw_1', 'best_ternary', 'best_configuration',
               'nf_coupled_nf_energy', 'nf_coupled_evap_energy', 'nf_coupled_specific_area', 'nf_coupled_no_stages',
               'ext_coupled_nf_energy', 'ext_coupled_evap_energy', 'ext_coupled_specific_area', 'ext_coupled_no_stages',
               'ext_evap_energy', 'nf_coupled_energy', 'tnf_solvent_consumption', 'ext_solvent_consumption', 'specific_membrane_area',
               'ext_stages_A', 'tea_status'] + \
              [f'{r}_{k}_reduction' for r in sus.REGIONS for k in ('gwp', 'cost')]


def out_path(dset1, dset2, solvent, suffix):
    return f'{OUT_DIR}{dset1}_{dset2}_{solvent}{suffix}_sustainability.csv.gz'


def partial_path(dset1, dset2, solvent, suffix):
    return f'{PARTIAL_DIR}{dset1}_{dset2}_{solvent}{suffix}_partial.json'


def _sums(values, samples):
    '''{sample_idx: [sum, n]} of a per-record array.'''
    s = pd.DataFrame({'v': values, 's': samples}).groupby('s')['v'].agg(['sum', 'count'])
    return {str(int(k)): [float(v['sum']), int(v['count'])] for k, v in s.iterrows()}


def process_file(task):
    dset1, dset2, solvent, suffix, capacity = task
    np.seterr(over='ignore', invalid='ignore', divide='ignore')  # infinite (infeasible) routes are expected
    path = tea_path(dset1, dset2, solvent, suffix)
    if not os.path.exists(path):
        return f'missing: {path}'
    capex.set_parameters(PLANT_CAPACITY_KG_PER_YEAR=capacity)
    df = pd.read_csv(path, usecols=lambda c: c in set(TEA_COLUMNS), low_memory=False)
    if 'tea_status' in df:  # records with invalid inputs are left out of all outputs and statistics
        df = df[df['tea_status'] == 'ok'].drop(columns='tea_status').reset_index(drop=True)
    df['solvent'] = solvent
    rec, red = sus.record_metrics(df)

    # consistency with the TEA: the OPEX / energy-GWP reductions must reproduce the TEA columns
    for r in sus.REGIONS:
        for mine, tea in ((f'{r}_opex_reduction', f'{r}_cost_reduction'), (f'{r}_gwp_energy_reduction', f'{r}_gwp_reduction')):
            if tea in df and len(df):
                dev = np.nanmax(np.abs(red[mine].to_numpy() - df[tea].clip(0, 1).fillna(0).to_numpy()))
                if dev > 1e-6:
                    print(f'WARNING {dset1}_{dset2}_{solvent}: {mine} deviates from TEA {tea} by up to {dev:.3g}')

    # feasibility class per record (model.feasibility): the statistics below average the reductions over the
    # records where NF and extraction are both feasible; the class shares are reported by the TEA statistics
    feas = feasibility_class(df)
    both = (feas == 'both').to_numpy()
    out = pd.concat([df[['pair_idx', 'sample_idx']], feas.rename('feasibility'), rec], axis=1)
    out.to_csv(out_path(dset1, dset2, solvent, suffix), index=False, float_format='%.5g', compression='gzip')

    # partial sums (per replicate) for the statistics, country maps and sensitivities
    samples = df['sample_idx'].to_numpy()
    sb = samples[both]
    part = {'n': _sums(np.ones(len(df)), samples), 'n_both': _sums(np.ones(int(both.sum())), sb),
            'reductions': {c: _sums(red[c].to_numpy()[both], sb) for c in red.columns},
            'country': {}, 'sensitivity': {},
            # previous convention (all valid records; infeasible routes 0 %): kept as '<column>_all' in the tables
            'reductions_all': {c: _sums(red[c].to_numpy(), samples) for c in red.columns},
            'country_all': {}, 'sensitivity_all': {}}
    x = sus.route_inputs(df)
    s = sus.solvent_burdens(x)
    c = sus.capex_terms(df, x)
    none = (df['best_configuration'] == 'none').to_numpy() | ~x['feasible']
    for row in pd.read_csv(COUNTRY_INPUT).itertuples(index=False):
        cm = sus.country_metrics(x, s, c, row)
        part['country'][row.iso_alpha] = {k: _sums(np.asarray(v)[both], sb) for k, v in cm.items()}
        part['country_all'][row.iso_alpha] = {k: _sums(np.where(none, 0, v), samples) for k, v in cm.items()}
    for key, kw in SENSITIVITIES.items():
        sens = sus.sensitivity(df, **kw)
        part['sensitivity'][key] = {col: _sums(sens[col].to_numpy()[both], sb) for col in sens.columns}
        part['sensitivity_all'][key] = {col: _sums(sens[col].to_numpy(), samples) for col in sens.columns}
    os.makedirs(PARTIAL_DIR, exist_ok=True)
    with open(partial_path(dset1, dset2, solvent, suffix), 'w') as f:
        json.dump(part, f)
    return f'ok: {dset1}_{dset2}_{solvent} ({len(df)} rows)'


def run_pairs(pairs, suffix, capacity, n_processes):
    os.makedirs(OUT_DIR, exist_ok=True)
    tasks = [(d1, d2, s, suffix, capacity) for d1, d2 in pairs for s in SOLVENTS]
    if n_processes > 1:
        with mp.Pool(n_processes) as pool:
            for msg in pool.imap_unordered(process_file, tasks):
                print(msg, flush=True)
    else:
        for t in tasks:
            print(process_file(t), flush=True)


# ---------------------------------------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------------------------------------

def load_partials(suffix):
    '''{(pair, solvent): partial dict}'''
    parts = {}
    for d1, d2 in DATASET_PAIRS:
        for s in SOLVENTS:
            p = partial_path(d1, d2, s, suffix)
            if os.path.exists(p):
                with open(p) as f:
                    parts[(f'{d1}_{d2}', s)] = json.load(f)
    return parts


def _means(parts, getter, keys):
    '''
    Per replicate: mean over records of the files in each group (pooled solvents unless 'solvent' in keys)
    -> DataFrame (group..., sample_idx, value).
    '''
    acc = {}
    for (pair, solvent), p in parts.items():
        g = {'pair': pair, 'solvent': solvent}
        gk = tuple(g[k] for k in keys)
        for rep, (sm, n) in getter(p).items():
            a = acc.setdefault(gk + (int(rep),), [0.0, 0])
            a[0] += sm
            a[1] += n
    rows = [dict(zip(keys + ['sample_idx'], k), value=v[0] / v[1]) for k, v in acc.items() if v[1]]
    return pd.DataFrame(rows)


def _mean_sd(vals, by):
    '''vals: (by..., sample_idx, metric columns) -> mean and _sd over the replicates.'''
    metric_cols = [c for c in vals.columns if c not in by + ['sample_idx']]
    if by:
        g = vals.groupby(by)[metric_cols]
        return g.mean().join(g.std(ddof=1).add_suffix('_sd')).reset_index()
    return vals[metric_cols].mean().to_frame().T.join(vals[metric_cols].std(ddof=1).to_frame().T.add_suffix('_sd'))


def reduction_tables(parts):
    '''Reductions [%]: by (pair, solvent), by pair (pooled solvents), overall (mean over pairs); per replicate.'''
    metrics = sorted(next(iter(parts.values()))['reductions'])
    out = {}
    for name, keys in (('by_solvent_and_combo', ['pair', 'solvent']), ('by_combo', ['pair'])):
        frames = [_means(parts, lambda p, m=m, src=src: p[src][m], keys).rename(columns={'value': m + tag})
                  .set_index(keys + ['sample_idx'])
                  for src, tag in (('reductions', ''), ('reductions_all', '_all')) for m in metrics]
        out[name] = (100 * pd.concat(frames, axis=1)).reset_index()
    out['overall'] = out['by_combo'].drop(columns='pair').groupby('sample_idx').mean().reset_index()
    return out


def abatement_tables(suffix):
    '''Abatement-cost statistics per replicate from the per-record files, over the records where NF and
    extraction are both feasible: share abating, share abating at negative cost (win-win) and median
    abatement cost [USD/t].'''
    cols = [f'{r}_abatement_cost_{b}' for r in sus.REGIONS for b in ('opex', 'tac')]
    rows = {'by_solvent_and_combo': [], 'by_combo': []}
    pooled = {}
    for d1, d2 in DATASET_PAIRS:
        for s in SOLVENTS:
            p = out_path(d1, d2, s, suffix)
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p, usecols=['sample_idx', 'feasibility'] + cols).assign(pair=f'{d1}_{d2}', solvent=s)
            pooled.setdefault(f'{d1}_{d2}', []).append(df)
            rows['by_solvent_and_combo'].append(df)
    def stats(g):
        # unsuffixed: records where NF and extraction are both feasible (model.feasibility);
        # '_all': all valid records (previous convention, kept)
        m = {}
        both = g['feasibility'] == 'both'
        for tag, sub in (('', g[both]), ('_all', g)):
            for r in sus.REGIONS:
                for b in ('opex', 'tac'):
                    v = sub[f'{r}_abatement_cost_{b}']
                    m[f'{r}_abating_share_{b}{tag}'] = 100 * v.notna().mean()
                    m[f'{r}_winwin_share_{b}{tag}'] = 100 * (v < 0).mean()
                    m[f'{r}_median_abatement_cost_{b}{tag}'] = v.median()
        return pd.Series(m)
    sc = pd.concat(rows['by_solvent_and_combo']).groupby(['pair', 'solvent', 'sample_idx']).apply(stats, include_groups=False).reset_index()
    pc = pd.concat([pd.concat(v) for v in pooled.values()]).groupby(['pair', 'sample_idx']).apply(stats, include_groups=False).reset_index()
    ov = pc.drop(columns='pair').groupby('sample_idx').mean().reset_index()
    return {'by_solvent_and_combo': sc, 'by_combo': pc, 'overall': ov}


def run_statistics(suffix):
    parts = load_partials(suffix)
    if not parts:
        print('No sustainability results found.')
        return
    red, ab = reduction_tables(parts), abatement_tables(suffix)
    for name, by in (('by_solvent_and_combo', ['pair', 'solvent']), ('by_combo', ['pair']), ('overall', [])):
        vals = red[name].merge(ab[name], on=by + ['sample_idx'])
        _mean_sd(vals, by).to_csv(f'{OUT_DIR}statistics_{name}{suffix}.csv', index=False)
    print(f'statistics written to {OUT_DIR}statistics_*{suffix}.csv')

    # countries and sensitivities: mean over records within a pair (pooled solvents), then over pairs
    def overall(getter):
        v = _means(parts, getter, ['pair']).groupby('sample_idx')['value'].mean()
        return 100 * v.mean(), 100 * v.std(ddof=1)
    countries = pd.read_csv(COUNTRY_INPUT)
    countries = countries.loc[:, ~countries.columns.str.startswith('Unnamed')]
    for src, tag in (('country', ''), ('country_all', '_all')):
        for k in sus.REDUCTION_METRICS:
            stats = [overall(lambda p, iso=iso, k=k, src=src: p[src][iso][k]) for iso in countries['iso_alpha']]
            countries[f'{k}_reduction{tag}'] = [m for m, _ in stats]
            countries[f'{k}_reduction{tag}_sd'] = [s for _, s in stats]
    countries.to_csv(f'{OUT_DIR}sustainability_by_country{suffix}.csv', index=False)
    rows = []
    for key in ['default'] + list(SENSITIVITIES):
        for r in sus.REGIONS:
            col = f'{r}_tac_reduction'
            row = {'case': key, 'region': r}
            for tag in ('', '_all'):
                getter = (lambda p, col=col, tag=tag: p['reductions' + tag][col]) if key == 'default' else \
                         (lambda p, key=key, col=col, tag=tag: p['sensitivity' + tag][key][col])
                row[f'tac_reduction{tag}'], row[f'tac_reduction{tag}_sd'] = overall(getter)
            rows.append(row)
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}sensitivity{suffix}.csv', index=False)
    print(f'country and sensitivity tables written to {OUT_DIR}')


def write_parameters(suffix):
    meta = {'capex': {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in capex.parameters().items()},
            'sensitivities': SENSITIVITIES,
            'sustainability': {'SOLVENT_RECOVERY': sus.SOLVENT_RECOVERY, 'RECOVERY_REFLUX_RATIO': sus.RECOVERY_REFLUX_RATIO,
                               'EOL_INCINERATION': sus.EOL_INCINERATION,
                               'ELECTRIC_HEAT_EFFICIENCY': sus.ELECTRIC_HEAT_EFFICIENCY,
                               'ELECTRICITY_FLOOR': sus.ELECTRICITY_FLOOR},
            'solvents': sus.solvent_table().reset_index().to_dict(orient='records'),
            'grid_scenarios': sus.grid_scenarios().to_dict(orient='records')}
    with open(f'{OUT_DIR}parameters{suffix}.json', 'w') as f:
        json.dump(meta, f, indent=1, default=str)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('targets', nargs='*')
    parser.add_argument('-n', '--n-processes', type=int, default=None)
    parser.add_argument('--post', action='store_true')
    parser.add_argument('--cratio-0', type=int, default=10)
    parser.add_argument('--cratio-target', type=int, default=100)
    parser.add_argument('--suffix', default=None, help='TEA results suffix (default _<cratio-0>_to_<cratio-target>)')
    parser.add_argument('--capacity', type=float, default=capex.PLANT_CAPACITY_KG_PER_YEAR, help='kg product / year')
    args = parser.parse_args()
    targets = list(args.targets)
    n_pos = int(targets.pop()) if targets and targets[-1].isdigit() else None
    args.n_processes = args.n_processes or n_pos or 1
    args.suffix = args.suffix or f'_{args.cratio_0}_to_{args.cratio_target}'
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
    if args.pairs:
        run_pairs(args.pairs, args.suffix, args.capacity, args.n_processes)
    if args.post:
        os.makedirs(OUT_DIR, exist_ok=True)
        capex.set_parameters(PLANT_CAPACITY_KG_PER_YEAR=args.capacity)
        write_parameters(args.suffix)
        run_statistics(args.suffix)
