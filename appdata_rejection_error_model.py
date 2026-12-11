'''
Binned error of the rejection predictions used by appdata_tea_input_generator.py (REJECTION_UNCERTAINTY = 'binned').

The appdata rejections are predicted by the 5 cross-validation models of the rejection model mcmpnn_v103 (trained on
NF10K; rejection_model_train.py, rejection_model_predict.py). The input generator takes the ensemble mean as the prediction and samples the true rejection from a
normal distribution around it, truncated at R_MAX (see the generator), with a sigma per predicted-rejection bin
(BIN_EDGES) from the errors on held-out NF10K records:
    sigma_mae  = MAE * sqrt(pi / 2)   (Gaussian-equivalent of the MAE; default of the generator)
    sigma_rmse = RMSE
The errors are heavy-tailed (few large misses; above R = 0.95, 69 % of the errors are within +-0.02): the RMSE is
inflated by the tails, and a truncated normal with sigma = RMSE shifts the sampled rejections at high R well below
the measured values (bin > 0.95: sampled mean 0.93 vs measured 0.97). With sigma_mae the sampled mean matches the
measured mean in every bin (calibration check printed by this script).

Held-out NF10K records:
    validation records of the CV folds -> out-of-fold prediction (the fold model that did not train on it)
    test records                       -> ensemble mean (as for appdata)

Error correlations (parameters of the generator):
    two solutes on the same membrane (REJECTION_RHO): batch-to-batch / operating variation shared by all solutes;
        cannot be estimated from NF10K (no batch information) -> assumption.
    the same solute on different membranes (REJECTION_RHO_MEMBRANES): solute-specific model error; estimated here
        (rho_membranes_estimate) as the intraclass correlation of the errors over membranes.

Reads (training results of rejection_model_train.py, published in results_appdata/training/mcmpnn_v103/):
    results_appdata/training/mcmpnn_v103/nf10k_processed_mcmpnn_v103.csv     per-fold predictions
    results_appdata/training/mcmpnn_v103/folds/fold_<i>_{val,test}.csv
Writes:
    data/appdata/rejection_error_model/mcmpnn_v103_error_model.json

Usage: python appdata_rejection_error_model.py [--training-dir results_appdata/training/mcmpnn_v103]
'''
import argparse
import json
import os

import numpy as np
import pandas as pd

MODEL_LABEL = 'mcmpnn_v103'
TRAINING_DIR = f'results_appdata/training/{MODEL_LABEL}'   # training results (predictions, folds)
RESULTS_FILE = f'nf10k_processed_{MODEL_LABEL}.csv'
FOLDS_DIR = 'folds'
N_FOLDS = 5

BIN_EDGES = [0.9, 0.95]   # inner edges of the predicted-rejection bins: (-inf, 0.9], (0.9, 0.95], (0.95, inf)

KEEP = ['rejection', 'solute_smiles', 'solvent', 'membrane']

OUT_PATH = f'data/appdata/rejection_error_model/{MODEL_LABEL}_error_model.json'


def load_held_out(training_dir=TRAINING_DIR):
    '''Held-out NF10K records with columns rejection, prediction, split, fold.'''
    res = pd.read_csv(os.path.join(training_dir, RESULTS_FILE), index_col=0, low_memory=False)
    pred_cols = [f'rejection_{MODEL_LABEL}_fold{i}' for i in range(N_FOLDS)]
    rows = []
    for i in range(N_FOLDS):
        ids = pd.read_csv(os.path.join(training_dir, FOLDS_DIR, f'fold_{i}_val.csv'), usecols=['id_original'])['id_original']
        d = res.loc[ids]
        rows.append(pd.DataFrame({**{c: d[c] for c in KEEP}, 'prediction': d[pred_cols[i]], 'split': 'val', 'fold': i}))
    ids = pd.read_csv(os.path.join(training_dir, FOLDS_DIR, 'fold_0_test.csv'), usecols=['id_original'])['id_original']
    d = res.loc[ids]
    rows.append(pd.DataFrame({**{c: d[c] for c in KEEP}, 'prediction': d[pred_cols].mean(axis=1),
                              'split': 'test', 'fold': -1}))
    df = pd.concat(rows)
    assert df.index.is_unique
    return df


def metrics(df):
    e = df['prediction'] - df['rejection']
    return {'n': int(len(df)), 'rmse': float(np.sqrt((e ** 2).mean())), 'mae': float(e.abs().mean()),
            'bias': float(e.mean()),
            'r2': float(1 - (e ** 2).sum() / ((df['rejection'] - df['rejection'].mean()) ** 2).sum())}


def bin_label(i, edges=BIN_EDGES):
    lo = '-inf' if i == 0 else f'{edges[i - 1]}'
    hi = 'inf' if i == len(edges) else f'{edges[i]}'
    return f'({lo}, {hi}]'


def rho_membranes(df):
    '''
    Error correlation of the same solute (same solvent) on different membranes: one-way intraclass correlation of
    the within-bin normal scores of the errors (Gaussian-copula scale), grouped by (canonical solute, solvent),
    after averaging the replicates per membrane. Solute-specific model error (e.g. size misjudged) that shifts the
    rejection on every membrane.
    '''
    from rdkit import Chem
    from scipy import stats
    d = df.copy()
    canon = {}
    for smi in d['solute_smiles'].astype(str).unique():
        m = Chem.MolFromSmiles(smi)
        canon[smi] = Chem.MolToSmiles(m) if m is not None else smi
    d['solute'] = d['solute_smiles'].astype(str).map(canon)
    err = d['rejection'] - d['prediction']
    d['z'] = err.groupby(d['bin']).transform(lambda x: stats.norm.ppf((stats.rankdata(x) - 0.5) / len(x)))
    m = d.groupby(['solute', 'solvent', 'membrane'])['z'].mean().reset_index()
    n = m.groupby(['solute', 'solvent'])['z'].transform('size')
    m = m[n >= 2]
    g = m.groupby(['solute', 'solvent'])['z']
    k, N, ni = g.ngroups, len(m), g.size()
    msb = (ni * (g.mean() - m['z'].mean()) ** 2).sum() / (k - 1)
    msw = ((m['z'] - g.transform('mean')) ** 2).sum() / (N - k)
    n0 = (N - (ni ** 2).sum() / N) / (k - 1)
    return {'value': float((msb - msw) / (msb + (n0 - 1) * msw)), 'groups': int(k), 'records': int(N)}


def calibration_check(df, model, r_max=0.999, seed=0):
    '''Measured vs sampled (truncated normal around the prediction) rejections of the held-out records, per bin.'''
    from scipy import special
    rng = np.random.default_rng(seed)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    print(f'calibration (truncated at {r_max}): mean and quantiles {q}')
    for b, g in df.groupby('bin'):
        p = g['prediction'].to_numpy()
        print(f"  {bin_label(b):12s} measured  mean {g['rejection'].mean():.3f}  {np.quantile(g['rejection'], q).round(3)}")
        for key in ('sigma_mae', 'sigma_rmse'):
            s = model[key][b]
            sim = p + s * special.ndtri(special.ndtr(rng.standard_normal(len(p))) * special.ndtr((r_max - p) / s))
            print(f"  {'':12s} {key:10s} {s:.3f} mean {sim.mean():.3f}  {np.quantile(sim, q).round(3)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--training-dir', default=TRAINING_DIR)
    a = p.parse_args()

    df = load_held_out(a.training_dir)
    df['bin'] = np.searchsorted(BIN_EDGES, df['prediction'], side='left')
    bins = [{'bin': int(b), 'predicted_rejection': bin_label(b), 'n': int(len(g)),
             'n_test': int((g['split'] == 'test').sum()), **{k: v for k, v in metrics(g).items() if k != 'n'}}
            for b, g in df.groupby('bin')]
    model = {
        'model_label': MODEL_LABEL,
        'files': {'results': f'{a.training_dir}/{RESULTS_FILE}', 'folds': f'{a.training_dir}/{FOLDS_DIR}'},
        'bin_edges': BIN_EDGES,
        'sigma_mae': [b['mae'] * np.sqrt(np.pi / 2) for b in bins],   # per bin, used by the input generator
        'sigma_rmse': [b['rmse'] for b in bins],
        'metrics': {'oof_validation': metrics(df[df['split'] == 'val']),
                    'test_ensemble_mean': metrics(df[df['split'] == 'test']),
                    'all_held_out': metrics(df)},
        'bins': bins,
        'rho_membranes_estimate': rho_membranes(df),
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w') as f:
        json.dump(model, f, indent=2)

    print(f"{len(df)} held-out NF10K records ({(df['split'] == 'val').sum()} OOF, {(df['split'] == 'test').sum()} test)")
    for k, m in model['metrics'].items():
        print(f"  {k:20s} " + ' '.join(f'{n}={v:.3f}' if isinstance(v, float) else f'{n}={v}' for n, v in m.items()))
    print(pd.DataFrame(bins).set_index('predicted_rejection').drop(columns='bin').round(3).to_string())
    calibration_check(df, model)
    r = model['rho_membranes_estimate']
    print(f"error correlation, same solute on different membranes: {r['value']:.3f} "
          f"({r['groups']} solute-solvent groups, {r['records']} solute-solvent-membrane combinations)")
    print(f'written to {OUT_PATH}')


if __name__ == '__main__':
    main()
