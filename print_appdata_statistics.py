'''Prints the numerical statistics quoted in the manuscript and SI that no other script writes out.

Reads the outputs of the appdata pipeline (TEA statistics, sustainability, membrane selection, optimization
screening, Pareto case study, error model). Conventions (appdata_vis_common): per replicate (sample_idx) the mean
over the records of a dataset pair (solvents pooled), then the unweighted mean over the 14 dataset pairs; reported
as mean ± SD over the 5 replicates. Reductions and technology shares are over the records where nanofiltration (NF)
and extraction are both feasible ('both'); feasibility-class shares are over all valid records.

Numbers written by other scripts are not repeated here (only pointed to):
    national energy savings     appdata_national_energy.py  (results_appdata/national_energy/)
    solvent exchange            appdata_figures.py si_i     (printed)
    rule-of-thumb decision line appdata_figures.py main_4_classification (printed); all dataset pairs and
                                both scenarios: appdata_si_tables.py decision_rules (ranges printed below)
    SI tables                   appdata_si_tables.py        (results_appdata/si_tables/)

Usage: python print_appdata_statistics.py [--suffix _10_to_100] [--fast]
       --fast skips the sections that read all TEA records (record counts, decision robustness, membrane choice).
'''
import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd

import appdata_vis_common as V

STAT = 'results_appdata/tea_statistics/'
SUS = 'results_appdata/sustainability/'
PARETO = 'results_appdata/pareto/ospemifene_bromophenoxyethanol'
ERROR_MODEL = 'data/appdata/rejection_error_model/mcmpnn_v103_error_model.json'
SAMPLES = 'data/appdata/samples/'
TRAIN = 'results_appdata/training/mcmpnn_v103/'
PM = V.pm
warnings.simplefilter('ignore', pd.errors.PerformanceWarning)


def header(title):
    print(f'\n{"=" * 100}\n{title}\n{"=" * 100}')


def rep_stats(path, by=None, cols=None):
    '''mean ± SD over replicates of the per-replicate unweighted mean over pairs (by=None) or per group.'''
    r = pd.read_csv(path)
    cols = cols or [c for c in r.columns if c not in ('pair', 'solvent', 'sample_idx', 'id')]
    if by is None:
        g = r.groupby('sample_idx')[cols].mean()
        return pd.DataFrame({'mean': g.mean(), 'sd': g.std(ddof=1)})
    g = r.groupby(by + ['sample_idx'])[cols].mean().groupby(by)
    return g.mean().join(g.std(ddof=1), rsuffix='_sd')


def show(df, cols, digits=1):
    print(df[cols].round(digits).to_string())


# ---------------------------------------------------------------------------------------------

def datasets(fast):
    header('1. Datasets and sampling')
    n = {}
    for d1, d2 in V.DATASET_PAIRS:
        pid = V.pair_id(d1, d2)
        n[pid] = len(pd.read_csv(f'{SAMPLES}{pid}_samples.csv', usecols=[0]))
    print('sampled solute pairs per dataset pair:', n)
    print(f'total sampled solute pairs: {sum(n.values()):,}')
    print(f'pair x solvent combinations (9 solvents): {9 * sum(n.values()):,}')
    if fast:
        return
    tot = val = 0
    for f in glob.glob(f'{V.TEA_DIR}*{V.TEA_SUFFIX}_results.csv'):
        s = pd.read_csv(f, usecols=['tea_status'])['tea_status']
        tot, val = tot + len(s), val + (s == 'ok').sum()
    print(f'TEA records (pair x solvent x replicate) after the ionic filter: {tot:,}; valid {val:,} '
          f'({100 * val / tot:.2f} %); invalid (solubility outside 1e-10..1e5 mol/m3) {tot - val:,} '
          f'({100 * (tot - val) / tot:.2f} %)')


def rejection_model():
    header('2. Rejection model, hold-out validation, uncertainty sampling')
    with open(ERROR_MODEL) as f:
        em = json.load(f)
    for k, m in em['metrics'].items():
        print(f'{k:20s} n={m["n"]:5d}  RMSE {m["rmse"]:.3f}  MAE {m["mae"]:.3f}  bias {m["bias"]:+.4f}  R2 {m["r2"]:.3f}')
    for b, s in zip(em['bins'], em['sigma_mae']):
        print(f'  bin {b["predicted_rejection"]:12s} n={b["n"]:5d}  MAE {b["mae"]:.3f}  RMSE {b["rmse"]:.3f}  '
              f'sigma = MAE*sqrt(pi/2) = {s:.3f}')
    # ensemble spread vs error on the NF10K test set
    f = glob.glob(f'{TRAIN}*test*ensemble*.csv') + glob.glob(f'{TRAIN}*ensemble*test*.csv')
    if f:
        t = pd.read_csv(f[0])
        cols = {c.lower(): c for c in t.columns}
        sd = next((cols[c] for c in cols if c in ('ensemble_sd', 'pred_std', 'std')), None)
        if sd is not None:
            print(f'  ensemble SD on the test set: median {t[sd].median():.3f} (file {f[0]})')
    print('  ensemble SD vs RMSE and the replicate SD of NF10K: see docs/methods_notes.md')


def membrane_selection():
    header('3. Membrane selection confidence (Monte Carlo, 10,000 draws; rho = 0.5, rho_m = 0.062)')
    files = sorted(f for f in glob.glob('results_appdata/membrane_selection_sensitivity/*.csv')
                   if not f.endswith('_summary.csv'))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f'records (pair x solvent), 8 API-P / Synthetic-P dataset pairs: {len(df):,}')
    for col in [c for c in df.columns if c.startswith('confidence_')]:
        c = df[col]
        print(f'  {col:24s} median {c.median():.3f}  >=0.5 {100 * (c >= 0.5).mean():5.1f} %  '
              f'>=0.9 {100 * (c >= 0.9).mean():5.2f} %')
    c = df['confidence_rho_0.5']
    print(f'  above random choice (1/n): {100 * (c > 1 / df["n_membranes"]).mean():.1f} %')
    print('  median by number of candidate membranes:',
          df.groupby('n_membranes')['confidence_rho_0.5'].median().round(3).to_dict())
    print('  share >= 0.5 by solvent (%):',
          df.groupby('solvent')['confidence_rho_0.5'].apply(lambda x: 100 * (x >= 0.5).mean()).round(1).to_dict())
    print(f'  selected membrane differs from the TEA input: '
          f'{100 * (df["selected_membrane"] != df["membrane_in_tea_input"]).mean():.2f} %')


def membrane_choice_tea():
    header('3b. Membrane choice in the TEA inputs (all 14 dataset pairs)')
    cols = ['pair_idx', 'solvent', 'best_membrane_ternary', 'best_membrane_binary', 'best_membrane_selectivity',
            'membrane_selection_confidence', 'membrane_selection_probabilities']
    df = V.load_all(V.TEA_SUFFIX, columns=cols, cache=False, valid_only=False)
    df = df.drop_duplicates(['pair', 'pair_idx', 'solvent'])
    print(f'pair x solvent combinations: {len(df):,}')
    print(f'  recovery-selected membrane differs from the most selective one: '
          f'{100 * (df["best_membrane_ternary"] != df["best_membrane_selectivity"]).mean():.1f} %')
    print(f'  concentration membrane differs from the ternary membrane: '
          f'{100 * (df["best_membrane_ternary"] != df["best_membrane_binary"]).mean():.1f} %')
    c = df['membrane_selection_confidence']
    print(f'  selection confidence: median {c.median():.3f}, mean {c.mean():.3f}, >=0.5 {100 * (c >= 0.5).mean():.1f} %')
    # Monte Carlo probabilities of every candidate membrane being the best one (sorted, descending)
    p = df['membrane_selection_probabilities'].map(lambda s: sorted(json.loads(s).values(), reverse=True))
    n = p.map(len)
    top = {k: p.map(lambda q: sum(q[:k])) for k in (1, 2, 3)}
    print(f'  above random choice (1/n): {100 * (c > 1 / n).mean():.1f} %; selected membrane is also the most '
          f'probable best one: {100 * np.isclose(c, top[1]).mean():.1f} %')
    print(f'  median share of draws in which the best membrane is among the 2 / 3 most probable ones: '
          f'{top[2].median():.3f} / {top[3].median():.3f}; top-3 share >= 0.8: {100 * (top[3] >= 0.8).mean():.1f} %')
    print('  by solvent (candidate membranes, median confidence, median top-3 share, % above random):')
    s = pd.DataFrame({'solvent': df['solvent'], 'n': n, 'c': c, 't3': top[3], 'r': c > 1 / n}).groupby('solvent')
    print(s.agg(n=('n', 'median'), confidence=('c', 'median'), top3=('t3', 'median'), above_random=('r', 'mean'))
          .round(3).to_string())
    print('  median selection confidence by dataset pair:',
          df.groupby('pair')['membrane_selection_confidence'].median().round(2).sort_values().to_dict())


def separation_space():
    header('4. Separation space (similarity, MW ratio, rejection selectivity; Fig. 2)')
    s = pd.read_csv(f'{STAT}summary_statistics.csv').set_index('separation')
    print('(median_rejection_selectivity: all solvents, all valid records; used in the Fig. 5a ranking)')
    show(s, ['median_similarity', 'median_mw_ratio', 'median_rejection_selectivity'], 3)
    # Fig. 2a: Acetonitrile; median log rejection selectivity per replicate, mean ± SD over the replicates
    d = V.load_all(V.TEA_SUFFIX, solvents=['Acetonitrile'])
    d = d.assign(rejsel=V.log_rejection_selectivity(d))
    m = d.groupby(['pair', 'sample_idx'])['rejsel'].median().groupby(level='pair').agg(['mean', 'std'])
    print('\nmedian log rejection selectivity in Acetonitrile (Fig. 2a; mean ± SD over replicates):')
    for pid, r in m.sort_values('mean').iterrows():
        print(f'  {pid:22s} {r["mean"]:.3f} ± {r["std"]:.3f}')
    n_one = ((d['solute_rejection_1'] >= 1) | (d['solute_rejection_2'] >= 1)).sum()
    print(f'  records with a rejection of 1 (excluded from the selectivity): {n_one} of {len(d):,}')
    c = pd.read_csv('results_appdata/geo/rejection_driver_correlations.csv').set_index('label')
    print('\nSpearman correlations with log rejection selectivity (|log MW ratio|, Tanimoto | MW, geometry | MW, Tanimoto):')
    show(c, ['n', 'rho_mw', 'rho_tan', 'rho_tan_mw', 'rho_geo_mw_tan', 'rho_mw_tan'], 2)
    print(f'  range rho(|log MW ratio|) {c["rho_mw"].min():.2f}..{c["rho_mw"].max():.2f}; '
          f'rho(Tanimoto | MW) {c["rho_tan_mw"].min():.2f}..{c["rho_tan_mw"].max():.2f}; '
          f'rho(geometry | MW, Tanimoto) {c["rho_geo_mw_tan"].min():.2f}..{c["rho_geo_mw_tan"].max():.2f}; '
          f'rho(MW ratio, Tanimoto) down to {c["rho_mw_tan"].min():.2f}')


def tea(suffix):
    header(f'5. TEA ({suffix}): feasibility, technology choice, energy, recovery, solvent')
    cols = ['share_both', 'share_only_nf', 'share_only_ext', 'share_infeasible', 'avg_e_win', 'avg_e_win_all',
            'ternary_cnf', 'binary_cnf', 'coupled', 'nf_anywhere', 'avg_recovery_for_best', 'avg_recovery_increase',
            'avg_solvent_reduction', 'nf_solvent_increase_share']
    o = rep_stats(f'{STAT}uncertainty_replicates_by_combo{suffix}.csv', cols=cols)
    print('mean over the 14 dataset pairs (± SD over replicates):')
    for c in cols:
        print(f'  {c:28s} {PM(o.loc[c, "mean"], o.loc[c, "sd"])} %')
    p = rep_stats(f'{STAT}uncertainty_replicates_by_combo{suffix}.csv', by=['pair'], cols=cols)
    p.index = [V.pair_label_from_id(i) for i in p.index]
    print('\nper dataset pair (mean over replicates):')
    show(p, cols)
    print('\nrange over dataset pairs:')
    show(p[cols].agg(['min', 'max']).T, ['min', 'max'])
    s = rep_stats(f'{STAT}uncertainty_replicates_by_solvent_and_combo{suffix}.csv', by=['solvent'],
                  cols=['avg_e_win', 'ternary_cnf', 'nf_anywhere', 'share_both', 'share_infeasible'])
    print('\nper solvent (mean over pairs and replicates):')
    show(s, ['avg_e_win', 'avg_e_win_sd', 'ternary_cnf', 'nf_anywhere', 'share_both', 'share_infeasible'])


GROUPS = {'API-P / Synthetic-P (synthesis-based sampling)': ('fda', 'uspto_p'),
          'Naturals / Pigments (random sampling)': ('coconut', 'pigs')}


def group_statistics(suffix):
    '''Main-text statistics separately for the synthesis-based (API-P, Synthetic-P) and the randomly sampled
    (Naturals, Pigments) dataset pairs: per replicate the unweighted mean over the pairs of the group, mean ± SD.'''
    import appdata_sustainability as SUS
    import appdata_figures_si as S
    header(f'5c. Statistics by product group ({suffix})')
    tea_cols = ['share_both', 'share_only_nf', 'share_only_ext', 'share_infeasible', 'ternary_cnf', 'binary_cnf',
                'coupled', 'nf_anywhere', 'avg_e_win', 'avg_recovery_for_best', 'avg_recovery_increase',
                'avg_solvent_reduction', 'nf_solvent_increase_share']
    red = SUS.reduction_tables(SUS.load_partials(suffix))['by_combo']
    ab = SUS.abatement_tables(suffix)['by_combo']
    sus_cols = [f'{r}_{k}' for r in V.REGIONS for k in ('gwp_energy_reduction', 'gwp_total_reduction', 'opex_reduction',
                                                        'tac_reduction')]
    ab_cols = [f'{r}_{k}_{b}' for r in V.REGIONS for k in ('winwin_share', 'median_abatement_cost') for b in ('tac', 'opex')]
    rob = S.robustness_records(suffix)
    for name, prods in GROUPS.items():
        ids = [V.pair_id(d1, d2) for d1, d2 in V.DATASET_PAIRS if d1 in prods]
        print(f'\n{name}: {len(ids)} dataset pairs')
        for path, cols in ((f'{STAT}uncertainty_replicates_by_combo{suffix}.csv', tea_cols),):
            r = pd.read_csv(path)
            g = r[r['pair'].isin(ids)].groupby('sample_idx')[cols].mean()
            for c in cols:
                print(f'  {c:32s} {PM(g[c].mean(), g[c].std(ddof=1))}')
        for df, cols in ((red, sus_cols), (ab, ab_cols)):
            g = df[df['pair'].isin(ids)].groupby('sample_idx')[cols].mean()
            for c in cols:
                print(f'  {c:32s} {PM(g[c].mean(), g[c].std(ddof=1))}')
        sh = rob[rob['pair'].isin(ids)]['decision'].value_counts(normalize=True).mul(100).round(1)
        print('  robustness (solute pairs x solvents, >= 1 feasible):', sh.to_dict())


def robustness(suffix):
    header('6. Decision robustness (share of solute pairs x solvents; >= 1 technology feasible)')
    import appdata_figures_si as S
    rob = S.robustness_records(suffix)
    tot = rob['decision'].value_counts(normalize=True).mul(100)
    print('all pairs, all solvents:', tot.round(1).to_dict())
    sh = S.robustness_shares(rob, [V.pair_id(*p) for p in V.DATASET_PAIRS])
    sh.index = [V.pair_label_from_id(i) for i in sh.index]
    print(sh.round(1).to_string())
    print('same decision in all samples (robust NF + robust other), by pair:',
          (sh['robust_nf'] + sh['robust_other']).round(1).sort_values().to_dict())
    print('NF best in > half of the samples (robust + majority), range over pairs: '
          f'{(sh["robust_nf"] + sh["majority_nf"]).min():.0f}-{(sh["robust_nf"] + sh["majority_nf"]).max():.0f} %')


def classes(suffix):
    header('7. Chemical classes (both feasible, mean ± SD over replicates)')
    for name, keys in (('genotoxin_plot_class', ['dset1', 'genotoxin_match', 'impurity_label']),
                       ('catalyst_plot_class', ['dset1', 'impurity_label']), ('api_class', ['dset2', 'api_class'])):
        f = f'{STAT}{name}_statistics{suffix}.csv'
        try:
            d = pd.read_csv(f)
        except FileNotFoundError:
            continue
        keys = keys or [c for c in d.columns[:4] if d[c].dtype == object]
        print(f'\n{name} ({f})')
        print(d[keys + ['n_pairs', 'avg_e_win', 'avg_e_win_sd', 'ternary_cnf']].round(1).to_string(index=False))


def sustainability(suffix):
    header(f'8. Sustainability ({suffix}; both feasible)')
    o = pd.read_csv(f'{SUS}statistics_overall{suffix}.csv').iloc[0]
    for r in V.REGIONS:
        parts = [f'{k} {PM(o[f"{r}_{k}_reduction"], o.get(f"{r}_{k}_reduction_sd", np.nan))}'
                 for k in ('gwp_energy', 'gwp_total', 'opex', 'tac', 'tac_incl_solvent')]
        print(f'  {r}: ' + ' | '.join(parts) + ' %')
    print('abatement (both feasible): abating share, win-win share (negative cost), median abatement cost (USD/t)')
    for r in V.REGIONS:
        print(f'  {r}: ' + ' | '.join(
            f'{b}: abating {o[f"{r}_abating_share_{b}"]:.1f} %, win-win {o[f"{r}_winwin_share_{b}"]:.1f} %, '
            f'median {o[f"{r}_median_abatement_cost_{b}"]:.0f}' for b in ('tac', 'opex')))
    print('grid decarbonization, GWP reduction of the energy demand (%): base (2023) and IEA WEO-2024 scenarios')
    for r in V.REGIONS:
        row = [f'base fossil {o[f"{r}_gwp_energy_reduction"]:.1f}', f'base el. {o[f"{r}_gwp_energy_reduction_base_elheat"]:.1f}']
        for sc in ('STEPS2030', 'STEPS2050', 'APS2050'):
            row.append(f'{sc} fossil {o[f"{r}_gwp_energy_reduction_{sc}_fossilheat"]:.1f} / '
                       f'el. {o[f"{r}_gwp_energy_reduction_{sc}_elheat"]:.1f}')
        print(f'  {r}: ' + ' | '.join(row))
    c = pd.read_csv(f'{SUS}sustainability_by_country{suffix}.csv')
    for k in ('gwp_energy_reduction', 'opex_reduction', 'tac_reduction'):
        v = c[c[k] > 0]
        lo, hi = v.loc[v[k].idxmin()], v.loc[v[k].idxmax()]
        print(f'  countries ({len(v)} with data) {k}: {lo[k]:.1f} ({lo["country"]}) - {hi[k]:.1f} ({hi["country"]})')
    s = pd.read_csv(f'{SUS}sensitivity{suffix}.csv')
    print('TAC sensitivity (EU):', s[s['region'] == 'EUR'].set_index('case')['tac_reduction'].round(1).to_dict())
    b = pd.read_csv(f'{SUS}statistics_by_combo{suffix}.csv').set_index('pair')
    b.index = [V.pair_label_from_id(i) for i in b.index]
    print('per dataset pair (%):')
    show(b, [f'{r}_{k}_reduction' for k in ('gwp_energy', 'opex', 'tac') for r in V.REGIONS])


def optimization(suffix):
    header('9. Optimization screening (Acetonitrile; valid records)')
    opti = V.load_opti(solvents=['Acetonitrile'], suffix=suffix)
    st = opti['opt_status'].value_counts()
    n = len(opti)
    print(f'screened records: {n} (8 dataset pairs x 50 solute pairs x 5 samples, valid only)')
    for k, v in st.items():
        print(f'  {k:24s} {v:4d} ({100 * v / n:.1f} %)')
    tnf_ok = n - st.get('tnf_infeasible', 0)
    print(f'  optimal among the {tnf_ok} TNF-feasible records: {100 * st.get("optimal", 0) / tnf_ok:.1f} %')
    ok = opti[opti['opt_status'] == 'optimal']
    r = 100 * ok['cmp_opt_nf_vs_tea_nf_reduction'].dropna()
    print(f'NF route energy, optimum vs TEA design (optimal records): median {r.median():.1f} % '
          f'(IQR {r.quantile(0.25):.1f}-{r.quantile(0.75):.1f}), mean {r.mean():.1f} %, '
          f'lower energy in {100 * (r > 0).mean():.1f} %')
    if 'cmp_opt_tnf_vs_tea_tnf_reduction' in ok:
        t = 100 * ok['cmp_opt_tnf_vs_tea_tnf_reduction'].dropna()
        print(f'ternary step only: median {t.median():.1f} % (IQR {t.quantile(0.25):.1f}-{t.quantile(0.75):.1f})')
    med = ok.groupby(['pair', 'sample_idx'])['cmp_opt_nf_vs_tea_nf_reduction'].median().mul(100)
    m = med.groupby('pair').agg(['mean', 'std'])
    m.index = [V.pair_label_from_id(i) for i in m.index]
    print('per-sample median reduction per pair (mean ± SD over samples):')
    print(m.round(1).to_string())
    sw_en = ((opti['best_ternary'] == 'extraction') & (opti['opt_best_ternary'] == 'nanofiltration')).sum()
    sw_ne = ((opti['best_ternary'] == 'nanofiltration') & (opti['opt_best_ternary'] == 'extraction')).sum()
    print(f'technology switches: extraction -> NF {sw_en} ({100 * sw_en / n:.1f} %), NF -> extraction {sw_ne}')
    rows = []
    for (pid, si), g in opti.groupby(['pair', 'sample_idx']):
        both = V.both_feasible(g)
        rows.append({'pair': pid, 'sample_idx': si,
                     'nf_best_tea': 100 * (g['best_ternary'] == 'nanofiltration').mean(),
                     'nf_best_opt': 100 * (g['opt_best_ternary'] == 'nanofiltration').mean(),
                     'e_red_tea': 100 * g.loc[both, 'energy_reduction'].mean(),
                     'e_red_opt': 100 * g.loc[both, 'opt_energy_reduction'].mean()})
    sh = pd.DataFrame(rows).groupby('pair').agg(['mean', 'std']).drop(columns='sample_idx')
    sh.index = [V.pair_label_from_id(i) for i in sh.index]
    print('Fig. 6b/d: ternary NF best (all screened) and mean energy reduction (both feasible), TEA vs optimized:')
    print(sh.round(1).to_string())
    d = (sh[('nf_best_opt', 'mean')] - sh[('nf_best_tea', 'mean')])
    e = (sh[('e_red_opt', 'mean')] - sh[('e_red_tea', 'mean')])
    print(f'  increase of the NF-best share: {d.min():.1f}-{d.max():.1f} pp; of the mean energy reduction: '
          f'{e.min():.1f}-{e.max():.1f} pp')


def solvent_drivers(suffix):
    '''Per-solvent NF benefit vs solvent volatility and rejection selectivity (main text, solvent paragraph).'''
    from scipy.stats import spearmanr
    header('5b. Solvent effects: Spearman r_s over the nine solvents (records with both technologies feasible)')
    d = V.load_all(suffix, columns=['solute_rejection_1', 'solute_rejection_2', 'energy_reduction', 'best_ternary',
                                    'solvent', 'sample_idx'] + V.FEASIBILITY_COLUMNS)
    d = d[V.both_feasible(d)]
    d = d.assign(rejsel=V.log_rejection_selectivity(d), nf=d['best_ternary'] == 'nanofiltration')
    g = d.groupby('solvent').agg(energy_reduction=('energy_reduction', 'mean'), nf_share=('nf', 'mean'),
                                 median_log_rejsel=('rejsel', 'median'))
    sol = pd.read_csv('data/appdata/solvents_appcat.csv', index_col=0)
    g = g.join(sol[['boiling_point', 'heat_of_evaporation']])
    print(g.round(3).to_string())
    for x in ('boiling_point', 'heat_of_evaporation', 'median_log_rejsel'):
        for y in ('energy_reduction', 'nf_share'):
            r, p = spearmanr(g[x], g[y])
            print(f'  {x:20s} vs {y:16s}: r_s = {r:+.2f}, p = {p:.3f}')


def decision_rules():
    '''Ranges of the decision-rule metrics over the dataset pairs (SI table decision_rules).'''
    import appdata_si_tables as T
    header('6b. Decision rules of all dataset pairs (appdata_si_tables.py decision_rules)')
    d = T.decision_rules()
    for sc, g in d.groupby('scenario', sort=False):
        print(f'  {sc}: test accuracy {g.test_accuracy.min():.2f}-{g.test_accuracy.max():.2f}, CV '
              f'{g.cv_accuracy.min():.2f}-{g.cv_accuracy.max():.2f}, slope {g.slope.min():.2f}-{g.slope.max():.2f}')
    print(f'  all: recall NF {d.recall_nf.min():.2f}-{d.recall_nf.max():.2f}, recall extraction '
          f'{d.recall_extraction.min():.2f}-{d.recall_extraction.max():.2f}')
    imp = d[d['pair'].str.endswith('-I')]
    print(f'  reaction-impurity pairs: test accuracy {imp.test_accuracy.min():.2f}-{imp.test_accuracy.max():.2f}')


def pareto():
    if not os.path.exists(f'{PARETO}_exotic_design.json'):
        print('\nPareto case study: results not found, skipped')
        return
    header('10. Pareto case study (API-P / API-R pair 1953, ospemifene / 2-(4-bromophenoxy)ethanol, PBI, Acetonitrile)')
    tin = pd.read_csv(f'{PARETO}_tea_inputs.csv')
    rcols = ['solute_rejection_1', 'solute_rejection_2']
    print('sampled rejections (product, impurity):', tin[rcols].round(3).values.tolist())
    print('  mean ± SD:', ', '.join(f'{c} {tin[c].mean():.3f} ± {tin[c].std(ddof=1):.3f}' for c in rcols))
    fr = pd.read_csv(f'{PARETO}_sf_rec_e_sf_all.csv')
    print('problems:', fr.groupby('kind')['status'].value_counts().to_dict())
    ok = fr[fr['status'] == 'optimal']
    sf = ok[ok['kind'] == 'sf_rec']
    print(f'sf_rec front: SF {sf["separation_factor"].min():.2f}-{sf["separation_factor"].max():.1f}')
    for si, g in sf.groupby('sample_idx'):
        print(f'  sample {si}: SF at recovery 0.3 {g.loc[g["level"].idxmin(), "separation_factor"]:.1f}, '
              f'at 0.95 {g.loc[g["level"].idxmax(), "separation_factor"]:.2f}')
    es = ok[(ok['kind'] == 'e_sf') & (np.isclose(ok['level'], 10))]
    print('min. energy at SF >= 10 (J/mol), recovery:',
          es[['sample_idx', 'molar_energy', 'recovery']].round(3).values.tolist())
    tea = V.read_tea(V.tea_path('fda', 'retro', 'Acetonitrile'))
    tea = tea[tea['pair_idx'] == tin['pair_idx'].iloc[0]].set_index('sample_idx')
    if 'nf_ternary_energy' in tea:
        red = 100 * (1 - es.set_index('sample_idx')['molar_energy'] / tea['nf_ternary_energy'])
        print('  ternary energy reduction vs TEA design per sample (%):', red.dropna().round(1).to_dict(),
              f'median {red.median():.1f}')
    v = pd.read_csv(f'{PARETO}_validation.csv')
    print(f'validation: {int(v["sim_valid"].sum())}/{len(v)} valid; max |rel. dev.| SF '
          f'{v["rel_dev_separation_factor"].abs().max():.1e}, energy {v["rel_dev_molar_energy"].abs().max():.1e}, '
          f'recovery {v["rel_dev_recovery"].abs().max():.1e}')
    with open(f'{PARETO}_exotic_design.json') as f:
        ex = json.load(f)
    print(f'highlighted design (Fig. 6i): sample {ex["sample_idx"]}, {ex["front"]} at recovery >= {ex["recovery_level"]}: '
          f'SF {ex["separation_factor"]:.1f}, recovery {ex["recovery"]:.2f}, {ex["molar_energy_J_per_mol"]:.3g} J/mol')


def case_studies():
    header('11. Case studies of Fig. 5e (API-P / API-R, Acetonitrile; median over NF-best samples)')
    if not os.path.exists('results_appdata/plotted_pairs_Acetonitrile.csv'):
        print('plotted pairs not found (appdata_figures.py extra_apis), skipped')
        return
    p = pd.read_csv('results_appdata/plotted_pairs_Acetonitrile.csv')
    print(f'plotted pairs (NF best in > half of the samples): {len(p)}')
    print(p.groupby('solute_class').size().to_dict())
    pick = p[p['solute_smiles_1'].str.contains('C1=C(C)ON=C1C1=C(F)C=CC=C1Cl', regex=False)
             | (p['pair_idx'] == 491)]   # thiothixene / N-desmethylthiothixene
    print(pick[['pair_idx', 'solute_class', 'n_samples', 'n_nf_best', 'energy_median', 'energy_min', 'energy_max',
                'recovery_median', 'recovery_min', 'recovery_max']].to_string(index=False))


def class_descriptors(suffix):
    '''Class trends vs the Fig. 2 descriptors (main text, chemical classes; SI table, appdata_si_tables.py).'''
    import appdata_si_tables as T
    header(f'7b. Chemical classes vs molecular descriptors (both feasible, classes with >= {T.CLASS_MIN_RECORDS} records)')
    t = T.class_descriptors(suffix)
    with pd.option_context('display.width', 200):
        print(t.to_string(index=False))
    print(T.class_descriptor_correlations(t).to_string(index=False))

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suffix', default=V.TEA_SUFFIX)
    ap.add_argument('--fast', action='store_true', help='skip the sections that read all TEA records')
    a = ap.parse_args()
    datasets(a.fast)
    rejection_model()
    membrane_selection()
    if not a.fast:
        membrane_choice_tea()
    separation_space()
    tea(a.suffix)
    if a.suffix == V.TEA_SUFFIX:
        tea('_10_to_1000')
    if not a.fast:
        robustness(a.suffix)
        group_statistics(a.suffix)
        if a.suffix == V.TEA_SUFFIX:
            group_statistics('_10_to_1000')
        solvent_drivers(a.suffix)
        decision_rules()
    classes(a.suffix)
    if not a.fast:
        class_descriptors(a.suffix)
    sustainability(a.suffix)
    optimization(a.suffix)
    pareto()
    case_studies()
    print('\nNational energy savings: results_appdata/national_energy/ (appdata_national_energy.py).')


if __name__ == '__main__':
    main()
