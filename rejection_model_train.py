'''
Training of the rejection model: 5 cross-validation models (multicomponent MPNN) on NF10K.

Settings: rejection_model/config.json (training data, split, loss weights, model hyperparameters).
    Test set: test_standard == 1 records (311). Cross-validation: stratified 5-fold split (rejection deciles, seed 42)
    of the remaining 5894 records; each fold model is trained for up to 500 epochs on four folds, and the checkpoint
    with the lowest weighted validation loss on the fifth fold is kept. Loss weights rise from 0.8 (R <= 0.2) to 1.2
    (R = 1) and are normalized to a mean of 1.

Outputs (<output-dir>, default results_appdata/rejection_model_runs/<label>; same layout as the published results in
results_appdata/training/<label>/):
    folds/fold_<i>_{train,val,test}.csv          split records with the predictions of fold model i
    <label>_fold<i>_report.json                  checkpoint, best epoch, validation and test metrics of fold model i
    nf10k_processed_<label>.csv                  all records with the predictions of every fold model
    <label>.json, <label>_best_models.json       combined reports and checkpoint paths (written when all folds exist)
    checkpoints/, logs/                          checkpoints and TensorBoard logs

The per-fold predictions are the input of appdata_rejection_error_model.py (--training-dir <output-dir>).
Folds can be trained in separate processes (e.g. one per GPU) with --folds and assembled with --assemble.
Training is not bit-reproducible on GPUs (nondeterministic kernels); the splits are (--check-splits compares them with
the published folds).

Usage:
    python rejection_model_train.py [--folds 0 1 2 3 4] [--output-dir DIR] [--epochs N] [--check-splits]
    python rejection_model_train.py --assemble [--output-dir DIR]
'''
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from rejection_model import features, splits
from rejection_model.mpnn import RejectionDataset, RejectionPredictor

warnings.filterwarnings('ignore', category=SyntaxWarning)

CONFIG_PATH = 'rejection_model/config.json'
PUBLISHED_DIR = 'results_appdata/training/{label}'


def load_config(path):
    with open(path) as f:
        return json.load(f)


def make_folds(cfg):
    data_df = pd.read_csv(cfg['training_data'])
    folds = splits.cross_validation_split(data_df, k=cfg['n_folds'], seed=cfg['seed'], bins=cfg['stratification_bins'],
                                          weight_parameters=cfg['weight_parameters'])
    return data_df, folds


def check_splits(folds, label):
    '''Compares the training and validation records (and their order) with the published folds.'''
    folder = os.path.join(PUBLISHED_DIR.format(label=label), 'folds')
    ok = True
    for i, (train_df, val_df, test_df) in enumerate(folds):
        for name, d in (('train', train_df), ('val', val_df), ('test', test_df)):
            ref = pd.read_csv(os.path.join(folder, f'fold_{i}_{name}.csv'), usecols=['id_original'])['id_original']
            same = (np.array_equal(d['id_original'].values, ref.values) if name != 'test'
                    else set(d['id_original']) == set(ref))
            ok &= same
            print(f'fold {i} {name:5s}: {len(d):5d} records, {"identical to" if same else "DIFFERENT from"} the published split')
    return ok


def train_fold(i, fold, cfg, out_dir, epochs=None):
    label, pm = cfg['model_label'], cfg['model_parameters']
    smiles, target, cont, cat = features.feature_columns()
    train_df, val_df, test_df = fold
    train_ds = RejectionDataset(train_df.copy(), smiles, cont, cat, target)
    val_ds = RejectionDataset(val_df.copy(), smiles, cont, cat, target)
    name = f'{label}_fold{i}'

    trainer = RejectionPredictor()
    report = trainer.train(train_ds, val_ds, model_name=name, checkpoint_dir=os.path.join(out_dir, 'checkpoints'),
                           log_dir=os.path.join(out_dir, 'logs'), n_smiles_components=len(smiles),
                           n_mp_layers=pm['n_mp_layers'], hidden_dim_mp=pm['hidden_dim_mp'],
                           hidden_dim_ffn=pm['hidden_dim_ffn'], n_ffn_layers=pm['n_ffn_layers'], dropout=pm['dropout'],
                           epochs=epochs or pm['epochs'], activation=pm['activation'],
                           message_passing=pm['message_passing'], aggregation=pm['aggregation'])
    path = os.path.abspath(trainer.best_model_path)
    if path.startswith(os.getcwd() + os.sep):  # inside the repository: relative path, as in the published reports
        path = os.path.relpath(path)
    # best_epoch: number of trained epochs of the kept checkpoint (checkpoint name: epoch index, from 0)
    report = {'best_model_path': path, 'best_epoch': trainer.best_epoch, **report}

    column = f'rejection_{name}'
    test_ds = RejectionDataset(test_df.copy(), smiles, cont, cat, target)
    for split, ds in (('train', train_ds), ('val', val_ds), ('test', test_ds)):
        rmse, mae, r2 = trainer.predict(ds, column)
        if split == 'test':
            report.update({'test_rmse': rmse, 'test_mae': mae, 'test_r2': r2})
        ds.data_df.to_csv(os.path.join(out_dir, 'folds', f'fold_{i}_{split}.csv'), index=False)
    report['val_loss_history'] = trainer.val_history
    with open(os.path.join(out_dir, f'{name}_report.json'), 'w') as f:
        json.dump(report, f)
    print(f"fold {i}: best checkpoint after {report['best_epoch']} epochs, validation RMSE {report['val_rmse']:.4f}, "
          f"test RMSE {report['test_rmse']:.4f}")


def assemble(cfg, out_dir):
    '''Combined reports and the per-record predictions of all fold models.'''
    label, k = cfg['model_label'], cfg['n_folds']
    reports = {}
    for i in range(k):
        path = os.path.join(out_dir, f'{label}_fold{i}_report.json')
        if not os.path.exists(path):
            print(f'fold {i} not trained yet ({path}); nothing assembled')
            return
        with open(path) as f:
            reports[f'fold{i}'] = json.load(f)
    data_df = pd.read_csv(cfg['training_data'])
    folds = [tuple(pd.read_csv(os.path.join(out_dir, 'folds', f'fold_{i}_{s}.csv')) for s in ('train', 'val', 'test'))
             for i in range(k)]
    res = splits.rebuild_predictions(folds, data_df)
    res.to_csv(os.path.join(out_dir, f'nf10k_processed_{label}.csv'))
    with open(os.path.join(out_dir, f'{label}.json'), 'w') as f:
        json.dump(reports, f)
    with open(os.path.join(out_dir, f'{label}_best_models.json'), 'w') as f:
        json.dump({fold: r['best_model_path'] for fold, r in reports.items()}, f)
    with open(os.path.join(out_dir, f'{label}_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
    val = [r['val_rmse'] for r in reports.values()]
    print(f'assembled {k} folds: mean validation RMSE {np.mean(val):.4f} -> {out_dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=CONFIG_PATH)
    p.add_argument('--folds', type=int, nargs='+', default=None, help='fold indices to train (default: all)')
    p.add_argument('--output-dir', default=None)
    p.add_argument('--epochs', type=int, default=None, help='override the number of epochs (e.g. for a quick test)')
    p.add_argument('--check-splits', action='store_true', help='compare the split with the published folds and exit')
    p.add_argument('--assemble', action='store_true', help='only assemble the results of trained folds')
    args = p.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or os.path.join('results_appdata', 'rejection_model_runs', cfg['model_label'])

    if args.assemble:
        assemble(cfg, out_dir)
        return
    data_df, folds = make_folds(cfg)
    if args.check_splits:
        raise SystemExit(0 if check_splits(folds, cfg['model_label']) else 1)

    os.makedirs(os.path.join(out_dir, 'folds'), exist_ok=True)
    for i in (args.folds if args.folds is not None else range(cfg['n_folds'])):
        train_fold(i, folds[i], cfg, out_dir, epochs=args.epochs)
    assemble(cfg, out_dir)


if __name__ == '__main__':
    main()
