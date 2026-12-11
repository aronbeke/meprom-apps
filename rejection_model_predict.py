'''
Rejection prediction with the 5 cross-validation models of the rejection model (ensemble).

Input: CSV with one row per record and the columns
    solute_smiles, solvent, membrane, pressure [bar], temperature [degC], permeance [L m-2 h-1 bar-1],
    process_configuration (CF: cross-flow, DE: dead-end)
Membranes and solvents must be listed in data/rejection_model/membrane_data.csv and solvent_data.csv (the model was
trained for the membranes of data/rejection_model/membrane_data.csv).
With --processed, the input already holds the model features (e.g. data/rejection_model/nf10k_processed.csv).

Output: the input columns, the model features, the prediction of every fold model (rejection_<label>_fold<i>), and
the ensemble mean and standard deviation (rejection_mean, rejection_fold_sd). The ensemble spread underestimates the
prediction error; the held-out error model of appdata_rejection_error_model.py describes it.
If the input has a measured 'rejection' column, RMSE, MAE and R2 of the ensemble mean are printed.

Usage:
    python rejection_model_predict.py <input.csv> <output.csv> [--models rejection_model/checkpoints] [--processed]
'''
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from rejection_model import features
from rejection_model.mpnn import RejectionDataset, RejectionPredictor

warnings.filterwarnings('ignore', category=SyntaxWarning)

CONFIG_PATH = 'rejection_model/config.json'
BEST_MODELS = 'results_appdata/training/{label}/{label}_best_models.json'


def load_models(models_path, label):
    '''{fold: checkpoint path}: a *_best_models.json file, or a folder with one <label>_fold<i>-*.ckpt per fold.'''
    if models_path.endswith('.json'):
        with open(models_path) as f:
            return json.load(f)
    found = {}
    for name in sorted(os.listdir(models_path)):
        if name.startswith(f'{label}_fold') and name.endswith('.ckpt'):
            fold = 'fold' + name[len(label) + 5:].split('-')[0]
            if fold in found:
                raise ValueError(f'More than one checkpoint for {fold} in {models_path}')
            found[fold] = os.path.join(models_path, name)
    return found


def predict(df, models, label):
    '''Adds the per-fold predictions, the ensemble mean and SD to df (features already processed).'''
    smiles, target, cont, cat = features.feature_columns()
    has_rejection = 'rejection' in df.columns and df['rejection'].notna().all()
    if has_rejection and 'loss_weight' not in df.columns:
        df['loss_weight'] = 1.0
    pred_cols = []
    for fold, path in sorted(models.items()):
        column = f'rejection_{label}_{fold}'
        data = df if has_rejection else df.drop(columns=['rejection'], errors='ignore')
        dataset = RejectionDataset(data.copy(), smiles, cont, cat, target)
        RejectionPredictor().predict(dataset, column, checkpoint_path=path)
        df[column] = dataset.data_df[column].values
        pred_cols.append(column)
        print(f'{fold}: {path}')
    df['rejection_mean'] = df[pred_cols].mean(axis=1)
    df['rejection_fold_sd'] = df[pred_cols].std(axis=1, ddof=1)
    if has_rejection:
        e = df['rejection_mean'] - df['rejection']
        r2 = 1 - (e ** 2).sum() / ((df['rejection'] - df['rejection'].mean()) ** 2).sum()
        print(f"ensemble mean: RMSE {np.sqrt((e ** 2).mean()):.4f}, MAE {e.abs().mean():.4f}, R2 {r2:.4f} (n = {len(df)})")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--config', default=CONFIG_PATH)
    p.add_argument('--models', default=None,
                   help='checkpoint folder or *_best_models.json (default: the published models of the config label)')
    p.add_argument('--processed', action='store_true', help='the input already holds the model features')
    args = p.parse_args()

    with open(args.config) as f:
        label = json.load(f)['model_label']
    models = load_models(args.models or BEST_MODELS.format(label=label), label)
    if not models:
        raise SystemExit(f'No checkpoints of {label} found.')

    df = pd.read_csv(args.input)
    if df.empty:
        raise SystemExit(f'No records in {args.input}')
    if not args.processed:
        df = features.process_input(df)
    df = predict(df, models, label)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f'{len(df)} records -> {args.output}')


if __name__ == '__main__':
    main()
