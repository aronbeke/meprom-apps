'''
Test / cross-validation split and loss weights of the rejection model.

Test set: the records with test_standard == 1 in the training data (5% of the records of every membrane with at least
10 records, drawn at random with seed 42 when the dataset was prepared).
Cross-validation: StratifiedKFold (5 folds, shuffled, seed 42) of the remaining records, stratified by rejection
deciles. Each fold model is trained on 4 folds and its checkpoint is selected on the 5th (validation) fold.
Loss weights: piecewise linear in the measured rejection (0.8 up to R = 0.2, rising linearly to 1.2 at R = 1),
normalized to a mean of 1 within the training (or validation) set.
'''
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

TEST_COLUMN = 'test_standard'


def rejection_weight(R, base=0.8, max_w=1.2, R_cutoff=0.2):
    '''Weight base up to R_cutoff, then linear increase to max_w at R = 1 (R clipped to [0, 1]).'''
    R = np.clip(R, 0, 1)
    ramp = np.where(R > R_cutoff, (R - R_cutoff) / (1 - R_cutoff), 0.0)
    return base + (max_w - base) * ramp


def loss_weights(df, base=0.8, max_w=1.2, R_cutoff=0.2):
    '''Adds the normalized rejection-based loss weights as column loss_weight (in place, returns df).'''
    df['loss_weight'] = df['rejection'].apply(lambda r: rejection_weight(r, base=base, max_w=max_w, R_cutoff=R_cutoff))
    df['loss_weight'] *= len(df) / df['loss_weight'].sum()
    return df


def cross_validation_split(data_df, target_column='rejection', k=5, seed=42, bins=10, weight_parameters=None):
    '''
    Returns k (train_df, val_df, test_df) tuples. Every record keeps its row position in data_df as 'id_original'.
    Training and validation sets are shuffled (random_state = fold index) and get loss weights; the test set gets
    unit weights.
    '''
    weight_parameters = weight_parameters or {}
    full_df = data_df.copy()
    full_df['id_original'] = full_df.index

    test_mask = full_df[TEST_COLUMN] == 1
    test_df = full_df[test_mask].reset_index(drop=True)
    cv_df = full_df[~test_mask].reset_index(drop=True)

    labels = pd.qcut(cv_df[target_column], q=bins, labels=False, duplicates='drop')
    set_folds = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(cv_df, labels))

    test_df = test_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df['loss_weight'] = 1.0

    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(set_folds):
        train_df = cv_df.iloc[train_idx].reset_index(drop=True).sample(frac=1, random_state=fold_idx).reset_index(drop=True)
        val_df = cv_df.iloc[val_idx].reset_index(drop=True).sample(frac=1, random_state=fold_idx).reset_index(drop=True)
        train_df = loss_weights(train_df, **weight_parameters)
        val_df = loss_weights(val_df, **weight_parameters)
        folds.append((train_df, val_df, test_df.copy()))

        used = set(train_df['id_original']) | set(val_df['id_original']) | set(test_df['id_original'])
        assert len(used) == len(full_df)
    return folds


def rebuild_predictions(folds, data_df):
    '''data_df with the per-fold prediction columns of all segments, aligned by id_original.'''
    out = data_df.copy()
    new_columns = sorted({c for fold in folds for d in fold for c in d.columns} - set(out.columns))
    for col in new_columns:
        out[col] = float('nan')
    for fold in folds:
        for d in fold:
            for col in new_columns:
                if col in d.columns:
                    out.loc[d['id_original'], col] = d[col].values
    return out
