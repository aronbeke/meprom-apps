'''Supplementary tables of the appdata study as CSV files (reproducible source of the SI tables).

Writes results_appdata/si_tables/si_table_<name>.csv:
    membranes             membranes: abbreviation, name, MWCO
    permeance             pure-solvent permeance per membrane and solvent (L m-2 h-1 bar-1)
    solvents              solvents: properties, extractor, solvent GWP and price (sustainability layer)
    dataset_pairs         per dataset pair: sampled pairs, valid TEA records, similarity tertile thresholds, medians
    rejection_error       hold-out error model of the rejection predictions (sampling sigma per bin)
    tea_parameters        TEA (process simulation) parameters
    regional_factors      emission factors and prices of the four highlighted regions
    capex_parameters      CAPEX / TAC layer parameters and sensitivities
    optimization_parameters  optimization screening and Pareto case study settings
    opti_screening        optimization screening outcome per dataset pair (Acetonitrile, 10 -> 100)
    national_energy       national energy savings (appdata_national_energy.py output, reformatted)
    class_descriptors     genotoxin / organocatalyst classes: energy reduction vs the molecular descriptors
    decision_rules        linear NF / extraction decision rule per dataset pair, both scenarios (10 -> 100, 10 -> 1000)

Usage: python appdata_si_tables.py [--suffix _10_to_100]
'''
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import appdata_vis_common as V
import model.dataset_calculations as DC
import model.energetics as EN

OUT_DIR = 'results_appdata/si_tables/'
SAMPLE_DIR = 'data/appdata/samples/'
PERMEANCE = 'data/appdata/permeance_data.csv'
SOLVENTS = 'data/appdata/solvents_appcat.csv'
THRESHOLDS = 'data/appdata/samples/similarity_thresholds_33_66.csv'
ERROR_MODEL = 'data/appdata/rejection_error_model/mcmpnn_v103_error_model.json'
NATIONAL = 'results_appdata/national_energy/national_energy_savings{suffix}.csv'
SUS_PARAMS = 'results_appdata/sustainability/parameters{suffix}.json'
TEA_STATS = 'results_appdata/tea_statistics/uncertainty_statistics_by_combo{suffix}.csv'
SUMMARY = 'results_appdata/tea_statistics/summary_statistics.csv'

# Membrane metadata (manufacturer data sheets; MWCO in g/mol), in the order of permeance_data.csv
MEMBRANES = [
    ('GMT-oNF-2', 'BORSIG GMT-oNF-2', 300),
    ('DM150', 'Evonik DuraMem 150', 150),
    ('DM300', 'Evonik DuraMem 300', 300),
    ('SS336', 'SolSep 030306', 500),
    ('PMS600', 'Evonik PuraMem S600', 600),
    ('NF270', 'DuPont FilmTec NF270', 150),
    ('NF90', 'DuPont FilmTec NF90', 200),
    ('DM500', 'Evonik DuraMem 500', 500),
    ('PBI', 'Polybenzimidazole (PBI)', 200),
]


def write(df, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f'{OUT_DIR}si_table_{name}.csv'
    df.to_csv(path, index=False)
    print(f'--- {name} ({path})')
    print(df.to_string(index=False))
    print()


def membranes():
    return pd.DataFrame(MEMBRANES, columns=['abbreviation', 'membrane', 'mwco_g_mol'])


def permeance():
    df = pd.read_csv(PERMEANCE, index_col=0)
    df.index.name = 'membrane'
    return df.reset_index()


def solvents(suffix):
    sol = pd.read_csv(SOLVENTS)
    with open(SUS_PARAMS.format(suffix=suffix)) as f:
        sus = pd.DataFrame(json.load(f)['solvents'])
    cols = ['solvent', 'gwp_production', 'gwp_eol', 'gwp_solvent', 'price_usd_kg']
    out = sol.merge(sus[[c for c in cols if c in sus]], on='solvent', how='left')
    return out.drop(columns=['solvent_smiles']).rename(columns={
        'boiling_point': 'boiling_point_K', 'heat_of_evaporation': 'heat_of_evaporation_J_mol',
        'density': 'density_kg_m3', 'viscosity': 'viscosity_Pa_s', 'molar_mass': 'molar_mass_kg_mol',
        'gwp_production': 'gwp_production_kg_kg', 'gwp_eol': 'gwp_end_of_life_kg_kg',
        'gwp_solvent': 'gwp_total_kg_kg'})


def dataset_pairs(suffix):
    thr = pd.read_csv(THRESHOLDS).rename(columns={'combination': 'pair'})
    stats = pd.read_csv(TEA_STATS.format(suffix=suffix))
    summ = pd.read_csv(SUMMARY).rename(columns={'separation': 'pair'})
    rows = []
    for d1, d2 in V.DATASET_PAIRS:
        pid = V.pair_id(d1, d2)
        n_sampled = len(pd.read_csv(f'{SAMPLE_DIR}{pid}_samples.csv', usecols=[0]))
        st = stats.set_index('pair').loc[pid]
        rows.append({'pair': pid, 'label': V.pair_label_from_id(pid), 'sampled_solute_pairs': n_sampled,
                     'valid_tea_records_per_replicate': round(st['n_rows']),
                     'share_both_feasible_pct': round(st['share_both'], 1),
                     'share_only_nf_pct': round(st['share_only_nf'], 1),
                     'share_only_extraction_pct': round(st['share_only_ext'], 1),
                     'share_infeasible_pct': round(st['share_infeasible'], 1)})
    out = pd.DataFrame(rows).merge(thr, on='pair', how='left')
    if {'median_similarity', 'median_mw_ratio'} <= set(summ.columns):
        out = out.merge(summ[['pair', 'median_similarity', 'median_mw_ratio']], on='pair', how='left')
    return out.rename(columns={'low_threshold': 'tanimoto_p33', 'high_threshold': 'tanimoto_p66'}).round(3)


def rejection_error():
    with open(ERROR_MODEL) as f:
        em = json.load(f)
    rows = []
    for b, s_mae, s_rmse in zip(em['bins'], em['sigma_mae'], em['sigma_rmse']):
        rows.append({'predicted_rejection_bin': b['predicted_rejection'], 'n_held_out': b['n'],
                     'n_test': b.get('n_test'), 'mae': b['mae'], 'rmse': b['rmse'], 'bias': b['bias'],
                     'sigma_used_mae_sqrt_pi_2': s_mae, 'sigma_rmse': s_rmse})
    for k, m in em['metrics'].items():
        rows.append({'predicted_rejection_bin': f'all ({k})', 'n_held_out': m['n'], 'mae': m['mae'],
                     'rmse': m['rmse'], 'bias': m['bias']})
    return pd.DataFrame(rows).round(4)


def tea_parameters():
    pm = EN.initiate_separation_parameters_appdata('Acetonitrile', np.nan, DC.heat_integration_efficiency)
    rows = [
        ('Membrane element area', 'A', pm['A'], 'm2'),
        ('Element length', 'l_e', pm['l_module'], 'm'),
        ('Spacer mesh size', 'l_mesh', pm['l_mesh'], 'm'),
        ('Spacer filament thickness', 'd_f', pm['df'], 'm'),
        ('Spacer angle', 'theta_s', pm['theta'], 'rad'),
        ('Number of envelopes', 'n_env', pm['n_env'], '-'),
        ('Envelope width', 'b_env', pm['b_env'], 'm'),
        ('Spacer height', 'h', pm['h'], 'm'),
        ('Elements in series per stage', 'n_e', pm['n_elements'], '-'),
        ('Discretization nodes per element', 'n_n', pm['nn'], '-'),
        ('Temperature', 'T', pm['T'], 'K'),
        ('Feed pressure (permeate at 0 barg)', 'p_0', pm['p0'] / 1e5, 'bar'),
        ('Design stage cut (stage feed sizing)', 'theta', pm['stage_cut'], '-'),
        ('Pump efficiency', 'eta_pump', pm['pump_eff'], '-'),
        ('Multiple-effect evaporator efficiency', 'eta_evap', pm['evap_eff'], '-'),
        ('Heat integration efficiency', 'eta_HI', DC.heat_integration_efficiency, '-'),
        ('Maximum ternary NF stages', 'n_max,TNF', 20, '-'),
        ('Maximum binary NF concentration stages', 'n_max,BNF', pm['max_concentration_stages'], '-'),
        ('Maximum extraction equilibrium stages', 'n_max,ext', EN.MAX_EXTRACTION_STAGES, '-'),
        ('Extractor-to-feed volume ratio per stage', '-', 1, '-'),
        ('Shift concentrations, coupled NF + evaporation', '-', 10, 'log-spaced points'),
        ('Maximum product feed concentration', 'c_A,0,max', 10, 'mol m-3'),
        ('Product feed concentration', 'c_A,0', 'min(0.25 S_A, 0.25 S_B, 10)', 'mol m-3'),
        ('Feed / target product-impurity molar ratio', '-', '10 / 100 (SI: 10 / 1000)', '-'),
        ('Operation of the concentration step', '-', pm['operation_mode'], '-'),
        ('Membrane price', '-', DC.cost_membrane, 'USD m-2'),
        ('Membrane lifetime', '-', DC.membrane_lifetime, 'h'),
        ('Membrane GWP', '-', DC.co2eq_membrane, 'kg CO2eq m-2'),
    ]
    return pd.DataFrame(rows, columns=['parameter', 'symbol', 'value', 'unit'])


def regional_factors():
    rows = [{'region': r, 'electricity_kg_co2eq_kwh': DC.electricity_kg_co2_eq[r],
             'heat_kg_co2eq_kwh': DC.heat_kg_co2_eq[r], 'electricity_usd_kwh': DC.electricity_usd[r],
             'heat_usd_kwh': DC.heat_usd[r]} for r in V.REGIONS]
    return pd.DataFrame(rows)


def capex_parameters(suffix):
    with open(SUS_PARAMS.format(suffix=suffix)) as f:
        p = json.load(f)
    rows = [('capex', k, v) for k, v in p['capex'].items()]
    rows += [('sustainability', k, v) for k, v in p['sustainability'].items()]
    for case, spec in p['sensitivities'].items():
        rows.append(('sensitivity', case, json.dumps(spec)))
    return pd.DataFrame(rows, columns=['group', 'parameter', 'value'])


def optimization_parameters():
    rows = [
        ('Solvent / scenario', 'Acetonitrile, 10 -> 100 (target SF 10)', 'Acetonitrile, 10 -> 100 (target SF 10)'),
        ('Records', '8 dataset pairs x 50 solute pairs x 5 parameter samples', 'API-P / API-R pair 1953 '
         '(ospemifene / 2-(4-bromophenoxy)ethanol), PBI, 5 parameter samples'),
        ('Selection of solute pairs', 'ternary NF feasible in >= 1 of 5 samples, random', 'case study'),
        ('Stages', 'TEA stages + 1 (max. 10); full superstructure <= 3 stages, recycle cascade above', '4, full superstructure'),
        ('Objective / constraints', 'min. molar energy; SF >= 10; recovery >= 0.5 x TEA recovery',
         'max. SF at recovery >= level; min. molar energy at SF >= level'),
        ('Recovery levels', '-', '0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95'),
        ('SF levels', '10', '2, 3, 5, 7.5, 10, 15, 20, 30, 50, 70'),
        ('Dilution limit', '2 x TEA cascade dilution', '2 x TEA cascade dilution'),
        ('Stage cut limit', '0.85', '0.75'),
        ('Concentration limit (mol m-3)', 'max(50, 20 x max. feed concentration)', 'max(50, 20 x max. feed concentration)'),
        ('Solubility limit', '0.95 x solubility', '0.95 x solubility'),
        ('Feed pressure limit (bar)', '30', '30'),
        ('Pump / pressure exchanger efficiency', '0.85 / 0.85', '0.85 / 0.85'),
        ('Temperature (K)', '293', '293'),
        ('Element / spacer geometry', 'as TEA (40 m2, 3 elements per stage, 10 nodes)', 'as TEA'),
        ('Feed flow and concentrations', 'from the TEA record', '17.66 m3 h-1; 10 / 1 mol m-3'),
        ('Multistart', '3 initialized starts (<= 10 attempts each)', '6 initialized starts (<= 15 attempts each)'),
        ('Solver', 'IPOPT 3.14.19 (Pyomo 6.9.3), 3000 iterations, 600 s per solve',
         'IPOPT 3.14.19 (Pyomo 6.9.3), 900 s per solve'),
    ]
    return pd.DataFrame(rows, columns=['setting', 'screening', 'pareto_case_study'])


def opti_screening(suffix):
    opti = V.load_opti(solvents=['Acetonitrile'], suffix=suffix)
    rows = []
    for pid, g in opti.groupby('pair', sort=False):
        st = g['opt_status'].value_counts()
        n = len(g)
        tnf_ok = n - st.get('tnf_infeasible', 0)
        ok = g[g['opt_status'] == 'optimal']
        red = 100 * ok['cmp_opt_nf_vs_tea_nf_reduction'].dropna()
        switch = ((g['best_ternary'] == 'extraction') & (g['opt_best_ternary'] == 'nanofiltration')).sum()
        rows.append({'pair': pid, 'label': V.pair_label_from_id(pid), 'screened': n,
                     'optimal': st.get('optimal', 0), 'tnf_infeasible': st.get('tnf_infeasible', 0),
                     'not_converged': st.get('tnf_not_converged', 0), 'stage_cap': st.get('tea_copied_stage_cap', 0),
                     'optimal_pct_of_tnf_feasible': round(100 * st.get('optimal', 0) / tnf_ok, 1) if tnf_ok else np.nan,
                     'median_nf_energy_reduction_pct': round(red.median(), 1),
                     'iqr_low_pct': round(red.quantile(0.25), 1), 'iqr_high_pct': round(red.quantile(0.75), 1),
                     'extraction_to_nf_switches': int(switch)})
    out = pd.DataFrame(rows)
    order = [V.pair_id(*p) for p in V.DATASET_PAIRS]
    return out.set_index('pair').reindex([p for p in order if p in set(out['pair'])]).reset_index()


def national_energy(suffix):
    df = pd.read_csv(NATIONAL.format(suffix=suffix))
    key = ['item', 'region', 'year']
    sav = df[df['section'] == 'result_savings']
    sep = df[df['section'] == 'result_separation_energy'][key + ['central']].rename(
        columns={'central': 'separation_energy_PJ_yr'})
    out = sav.merge(sep, on=key, how='left').rename(columns={
        'item': 'method', 'central': 'savings_PJ_yr', 'sd_model': 'savings_sd_model_PJ_yr',
        'low': 'savings_low_PJ_yr', 'high': 'savings_high_PJ_yr'})
    keep = ['method', 'region', 'scope', 'year', 'separation_energy_PJ_yr', 'savings_PJ_yr', 'savings_sd_model_PJ_yr',
            'savings_low_PJ_yr', 'savings_high_PJ_yr', 'formula', 'sources']
    return out[[c for c in keep if c in out]].round(1)


CLASS_MIN_RECORDS = 300


def class_descriptors(suffix, min_records=CLASS_MIN_RECORDS):
    '''
    Genotoxin and organocatalyst classes (V.impurity_classes; multi-label genotoxin classes counted in every class)
    with >= min_records records where NF and extraction are both feasible (all solvents and replicates pooled):
    mean energy reduction and median Tanimoto similarity, |log10 MW ratio| and log rejection selectivity.
    Spearman correlations over the classes: class_descriptor_correlations().
    '''
    pairs = [p for p in V.DATASET_PAIRS if p[1] in V.CLASS_COLUMNS]
    cols = sorted(set(list(V.CLASS_COLUMNS.values()) + V.FEASIBILITY_COLUMNS + [
        'match_basis', 'solute_mw_1', 'solute_mw_2', 'similarity', 'energy_reduction', 'solute_rejection_1',
        'solute_rejection_2', 'solute_smiles_1', 'solute_smiles_2', 'sample_idx']))
    c = V.impurity_classes(V.load_all(suffix, pairs, columns=cols))
    c = c[V.both_feasible(c)]
    c = c.assign(lmw=np.abs(np.log10(c['solute_mw_1'] / c['solute_mw_2'])), rejsel=V.log_rejection_selectivity(c),
                 e=100 * c['energy_reduction'].clip(lower=0))
    g = (c.groupby(['dset2', 'dset1', 'impurity_label'])
          .agg(records=('e', 'size'), energy_reduction_pct=('e', 'mean'), median_similarity=('similarity', 'median'),
               median_abs_log_mw_ratio=('lmw', 'median'), median_log_rejsel=('rejsel', 'median'))
          .reset_index())
    g = g[g['records'] >= min_records]
    g.insert(0, 'class_type', g.pop('dset2').map({'genotoxic': 'genotoxin', 'catalyst': 'organocatalyst'}))
    g.insert(1, 'product', g.pop('dset1').map({'fda': 'API-P', 'uspto_p': 'Synthetic-P'}))
    return g.sort_values(['class_type', 'energy_reduction_pct'], ascending=[False, True]).round(3).reset_index(drop=True)


def class_descriptor_correlations(table):
    '''Spearman rho of the class energy reduction with the class medians, per class type.'''
    from scipy.stats import spearmanr
    rows = []
    for ct, h in table.groupby('class_type', sort=False):
        row = {'class_type': ct, 'classes': len(h)}
        for k in ('median_similarity', 'median_abs_log_mw_ratio', 'median_log_rejsel'):
            rho, p = spearmanr(h['energy_reduction_pct'], h[k])
            row[f'rho_{k}'], row[f'p_{k}'] = round(rho, 2), float(f'{p:.2g}')
        row['similarity_min'], row['similarity_max'] = h['median_similarity'].min(), h['median_similarity'].max()
        rows.append(row)
    return pd.DataFrame(rows)


DECISION_SUFFIXES = ('_10_to_100', '_10_to_1000')


def decision_rules(suffixes=DECISION_SUFFIXES, x_lim=2, y_lim=10):
    '''
    Linear decision rule ΔlogΨ = w log(ρ) + b (NF preferred below the line) per dataset pair and scenario, fitted as in
    Fig. 3(g) / SI F (main_4_classification, model.appdata_vis.class_for_energy): class-balanced logistic regression on
    the records where NF and extraction are both feasible, all solvents and replicates pooled, log(ρ) <= x_lim and
    ΔlogΨ <= y_lim, 90/10 train/test split (random_state 0), 5-fold CV accuracy on the training set. Test-set accuracy,
    balanced accuracy and recall of both classes (NF preferred, extraction preferred) are reported.
    '''
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, recall_score
    from sklearn.model_selection import cross_val_score, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cols = ['solute_solubility_1', 'solute_solubility_2', 'solute_extractor_solubility_1',
            'solute_extractor_solubility_2', 'solute_rejection_1', 'solute_rejection_2', 'best_ternary']
    rows = []
    for suffix in suffixes:
        for d1, d2 in V.DATASET_PAIRS:
            df = V.load_pair(d1, d2, suffix, columns=cols + V.FEASIBILITY_COLUMNS)
            df = df[V.both_feasible(df)]
            df = df[(df['solute_rejection_1'] < 1) & (df['solute_rejection_2'] < 1)]
            with np.errstate(divide='ignore', invalid='ignore'):
                y = np.abs(np.log10(df['solute_extractor_solubility_1'] / df['solute_solubility_1'])
                           - np.log10(df['solute_extractor_solubility_2'] / df['solute_solubility_2'])).to_numpy()
            x = V.log_rejection_selectivity(df).to_numpy()
            lab = (df['best_ternary'] == 'nanofiltration').to_numpy().astype(int)
            keep = np.isfinite(x) & np.isfinite(y) & (x <= x_lim) & (y <= y_lim)
            x, y, lab = x[keep], y[keep], lab[keep]
            row = {'scenario': suffix.lstrip('_').replace('_to_', ' -> '), 'pair': V.pair_label(d1, d2),
                   'records': len(x), 'nf_preferred_pct': round(100 * lab.mean(), 1) if len(x) else np.nan}
            if len(x) < 50 or lab.min() == lab.max() or min(lab.sum(), len(lab) - lab.sum()) < 10:
                rows.append(row)
                continue
            X = np.column_stack([x, y])
            Xtr, Xte, ytr, yte = train_test_split(X, lab, test_size=0.1, random_state=0)
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced')).fit(Xtr, ytr)
            cv = cross_val_score(clf, Xtr, ytr, cv=5).mean()
            pred = clf.predict(Xte)
            (w0, w1), b0 = clf[1].coef_[0], clf[1].intercept_[0]
            (mx, my), (sx, sy) = clf[0].mean_, clf[0].scale_
            slope = -(w0 / w1) * sy / sx                      # back-transformed to the unscaled descriptors
            intercept = my + sy * (w0 / w1 * mx / sx - b0 / w1)
            row.update(slope=round(slope, 2), intercept=round(intercept, 2), cv_accuracy=round(cv, 2),
                       test_accuracy=round((pred == yte).mean(), 2),
                       balanced_accuracy=round(balanced_accuracy_score(yte, pred), 2),
                       recall_nf=round(recall_score(yte, pred, pos_label=1), 2),
                       recall_extraction=round(recall_score(yte, pred, pos_label=0), 2))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suffix', default=V.TEA_SUFFIX)
    a = ap.parse_args()
    write(membranes(), 'membranes')
    write(permeance(), 'permeance')
    write(solvents(a.suffix), 'solvents')
    write(dataset_pairs(a.suffix), 'dataset_pairs')
    write(rejection_error(), 'rejection_error')
    write(tea_parameters(), 'tea_parameters')
    write(regional_factors(), 'regional_factors')
    write(capex_parameters(a.suffix), 'capex_parameters')
    write(optimization_parameters(), 'optimization_parameters')
    write(opti_screening(a.suffix), 'opti_screening')
    write(national_energy(a.suffix), 'national_energy')
    cls = class_descriptors(a.suffix)
    write(cls, 'class_descriptors')
    write(class_descriptor_correlations(cls), 'class_descriptor_correlations')
    write(decision_rules(), 'decision_rules')


if __name__ == '__main__':
    main()
