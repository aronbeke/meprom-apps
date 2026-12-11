'''
Sensitivity of the membrane selection confidence to the solute error correlation rho
(appdata_tea_input_generator.py, REJECTION_UNCERTAINTY = 'binned').

For every pair in the TEA input files of a dataset pair (data/appdata/tea_samples/<dset1>_<dset2>_<solvent>.csv,
written by the input generator), the membrane selection Monte Carlo (select_membrane) is repeated with the binned
error model for each rho in RHOS, and with the previous ensemble method, with the membrane-selection criterion of
the generator (MEMBRANE_SELECTION: NF recovery at the target ratio, or selectivity). The selected membrane
(ensemble-mean predictions) does not depend on rho; only the confidence (probability that it is the best) does.
The NF recovery table of the ratio (results_appdata/membrane_selection/) is built if missing.

Needs the rejection predictions in data/appdata/rejection/output/, discovered per solvent exactly as the
input generator does (load_rejection_predictions: every CSV whose name carries the solvent name).

Writes results_appdata/membrane_selection_sensitivity/<dset1>_<dset2>.csv: one row per pair and solvent with
    selected_membrane, n_membranes, confidence_ensemble, confidence_rho_<rho> ...
and prints the median confidence and the share of pairs with confidence >= 0.5 / 0.9 per rho and solvent.

Usage: python appdata_membrane_selection_sensitivity.py <dset1> <dset2> [--rhos 0 0.25 0.5 0.75 0.9]
                                                       [--rho-membranes 0.06] [--solvents Acetone ...] [--max-pairs N]
                                                       [--membrane-selection recovery|selectivity]
                                                       [--cratio-0 10 --cratio-target 100]
'''
import argparse
import os

import numpy as np
import pandas as pd

import appdata_tea_input_generator as G

RHOS = [0.0, 0.25, 0.5, 0.75, 0.9]
OUT_DIR = 'results_appdata/membrane_selection_sensitivity'


def pair_rejections(rejection_lookup, membranes, smiles_1, smiles_2):
    '''{membrane: ensemble predictions} of both solutes, membranes with both predictions (as the generator).'''
    rej_1, rej_2 = {}, {}
    for mem in membranes:
        r1 = rejection_lookup.get((mem, smiles_1))
        r2 = rejection_lookup.get((mem, smiles_2))
        if r1 is not None and r2 is not None:
            rej_1[mem], rej_2[mem] = r1, r2
    return rej_1, rej_2


def run_solvent(dset1, dset2, solvent, rhos, max_pairs, seed, rho_m=None, recovery_table=None):
    path = f'data/appdata/tea_samples/{dset1}_{dset2}_{solvent}.csv'
    if not os.path.exists(path):
        print(f'{path} not found, skipped')
        return None
    pairs = (pd.read_csv(path, usecols=['pair_idx', 'solute_smiles_1', 'solute_smiles_2', 'membrane',
                                        'solute_diffusivity_1', 'solute_diffusivity_2'])
             .drop_duplicates('pair_idx'))
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs.sample(max_pairs, random_state=seed)
    perm_df = pd.read_csv('data/appdata/permeance_data.csv', index_col=0)
    membranes = perm_df[perm_df[G.SOLVENT_SPELLING[solvent]].notna()].index.tolist()
    # the same multi-file discovery the input generator uses: the predictions of one solvent are split over
    # several files (the original run plus the deltas for newly sampled molecules), so reading a single
    # <solvent>_predicted.csv would silently drop every molecule predicted later
    rejections, rejection_paths = G.load_rejection_predictions(solvent)
    print(f'{solvent}: rejection predictions from {[os.path.basename(x) for x in rejection_paths]}', flush=True)
    lookup = G.build_rejection_lookup(rejections)
    models = {rho: G.RejectionErrorModel(rho=rho, rho_m=rho_m) for rho in rhos}
    fom = G.NFRecoveryFoM(recovery_table, solvent) if recovery_table is not None else None
    rng = np.random.default_rng(seed)

    rows = []
    for p in pairs.itertuples(index=False):
        rej_1, rej_2 = pair_rejections(lookup, membranes, p.solute_smiles_1, p.solute_smiles_2)
        if not rej_1:
            continue
        log_d = 0.5 * (np.log10(p.solute_diffusivity_1) + np.log10(p.solute_diffusivity_2))
        membrane, conf, _ = G.select_membrane(rej_1, rej_2, rng, None, fom, log_d)
        row = {'pair_idx': p.pair_idx, 'solvent': solvent, 'selected_membrane': membrane,
               'membrane_in_tea_input': p.membrane, 'n_membranes': len(rej_1), 'confidence_ensemble': conf}
        for rho, m in models.items():
            row[f'confidence_rho_{rho:g}'] = G.select_membrane(rej_1, rej_2, rng, m, fom, log_d)[1]
        rows.append(row)
    return pd.DataFrame(rows)


def summary(df, rhos):
    cols = ['confidence_ensemble'] + [f'confidence_rho_{rho:g}' for rho in rhos]
    out = []
    for solvent, g in [('all', df)] + list(df.groupby('solvent')):
        for c in cols:
            out.append({'solvent': solvent, 'method': c.replace('confidence_', ''), 'n_pairs': len(g),
                        'median_confidence': g[c].median(), 'share_ge_0.5': (g[c] >= 0.5).mean(),
                        'share_ge_0.9': (g[c] >= 0.9).mean()})
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dset1')
    p.add_argument('dset2')
    p.add_argument('--rhos', type=float, nargs='+', default=RHOS)
    p.add_argument('--solvents', nargs='+', default=G.SOLVENTS)
    p.add_argument('--rho-membranes', type=float, default=None,
                   help='same solute on different membranes (default: NF10K estimate of the error model)')
    p.add_argument('--max-pairs', type=int, default=None, help='random subset of pairs per solvent')
    p.add_argument('--seed', type=int, default=G.SEED)
    p.add_argument('--membrane-selection', choices=['recovery', 'selectivity'], default=G.MEMBRANE_SELECTION)
    p.add_argument('--cratio-0', type=float, default=G.CRATIO_0)
    p.add_argument('--cratio-target', type=float, default=G.CRATIO_TARGET)
    a = p.parse_args()

    table = (G.load_nf_recovery_table(a.cratio_0, a.cratio_target) if a.membrane_selection == 'recovery' else None)
    frames = [run_solvent(a.dset1, a.dset2, s, a.rhos, a.max_pairs, a.seed, a.rho_membranes, table)
              for s in a.solvents]
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        raise SystemExit(
            f'No pair of {a.dset1}-{a.dset2} had rejection predictions for both solutes in any of the solvents '
            f'{a.solvents}. Check that data/appdata/rejection/output/ holds the predictions of the current '
            f'sampling (the TEA input files in data/appdata/tea_samples/ were built from them).')
    df = pd.concat(frames, ignore_index=True)
    mismatch = (df['selected_membrane'] != df['membrane_in_tea_input']).mean()
    if mismatch:
        print(f'WARNING: {100 * mismatch:.1f} % of the selected membranes differ from the TEA input files '
              '(rejection predictions changed since the input generation?)')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f'{a.dset1}_{a.dset2}.csv')
    df.to_csv(out, index=False)
    s = summary(df, a.rhos)
    s.to_csv(out.replace('.csv', '_summary.csv'), index=False)
    print(s[s['solvent'] == 'all'].round(3).to_string(index=False))
    print(f'written to {out}')


if __name__ == '__main__':
    main()
