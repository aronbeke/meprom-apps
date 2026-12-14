'''
Rejection model (mcmpnn_v103): training, test and hold-out validation figures (SI D).

Data: results_appdata/training/mcmpnn_v103 (per-fold predictions, fold splits, run reports), produced by
rejection_model_train.py.

    si_d_parity        mean prediction of the 5 fold models vs measured rejection, NF10K (train/val grey, test coloured)
    si_d_by_membrane   the same per membrane (3 x 3)
    si_d_by_solvent    the same per solvent (the 9 appdata solvents, 3 x 3)
    si_d_holdout       hold-out validation behind the rejection uncertainty of the TEA inputs (appdata_rejection_error_model):
                       out-of-fold + test predictions, errors per predicted-rejection bin, sigma per bin, calibration
'''
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import special, stats
import appdata_vis_common as V
import appdata_rejection_error_model as EM

TEA_SUFFIX = V.TEA_SUFFIX  # set by appdata_figures.run (unused: the training data do not depend on it)

OI = V.OKABE_ITO
TRAIN_COLOR = '#C8C8C8'
TEST_COLOR = OI['blue']
S_POINT = 2
LIM = (-0.5, 1.0)
N_FOLDS = EM.N_FOLDS
TARGET = 'rejection'

# solvents / membranes of the appdata TEA, training-data names; display names as in the other SI figures
SOLVENTS_TRAIN = {'Acetone': 'Acetone', 'Acetonitrile': 'Acetonitrile', 'Ethanol': 'Ethanol', 'Methanol': 'Methanol',
                  'Dimethylformamide': 'Dimethyl formamide', 'Ethyl acetate': 'Ethyl acetate',
                  '2-Methyltetrahydrofuran': 'Methyl tetrahydrofuran', 'Toluene': 'Toluene', 'Water': 'Water'}
MEMBRANES = V.MEMBRANES


def predictions():
    '''NF10K records with the mean prediction of the 5 fold models (column pred_mean) and the split flag test_standard.'''
    df = pd.read_csv(f'{EM.TRAINING_DIR}/{EM.RESULTS_FILE}', index_col=0, low_memory=False)
    df['pred_mean'] = df[[f'{TARGET}_{EM.MODEL_LABEL}_fold{i}' for i in range(N_FOLDS)]].mean(axis=1)
    return df


def metric_text(y, p):
    e = p - y
    rmse, mae = np.sqrt((e ** 2).mean()), e.abs().mean()
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return rmse, mae, r2


def parity(ax, df, title=None, annotate=True, s=S_POINT):
    tr, te = df[df['test_standard'] == 0], df[df['test_standard'] == 1]
    ax.scatter(tr[TARGET], tr['pred_mean'], color=TRAIN_COLOR, s=s, lw=0, rasterized=True, label='Train / validation')
    ax.scatter(te[TARGET], te['pred_mean'], color=TEST_COLOR, s=s, lw=0, rasterized=True, label='Test')
    ax.plot(LIM, LIM, '--', color='0.4', lw=0.5)
    ax.set_xlim(LIM); ax.set_ylim(LIM)
    ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_aspect('equal')
    if title:
        ax.set_title(title, pad=2)
    if annotate:
        lines = [f'n = {len(tr)} / {len(te)}']
        if len(te) >= 5:
            rmse, mae, r2 = metric_text(te[TARGET], te['pred_mean'])
            lines.append(f'test RMSE {rmse:.3f}')
        ax.text(0.04, 0.96, '\n'.join(lines), transform=ax.transAxes, ha='left', va='top', fontsize=5, linespacing=1.1)


@V.figure('si_d_parity', 'PLOT D: rejection model parity, NF10K (train/validation and test)')
def si_d_parity():
    df = predictions()
    fig, ax = plt.subplots(figsize=(5.5 / 2.54, 5.5 / 2.54))
    parity(ax, df, annotate=False, s=3)
    te = df[df['test_standard'] == 1]
    rmse, mae, r2 = metric_text(te[TARGET], te['pred_mean'])
    ax.text(0.04, 0.96, f'Test (n = {len(te)})\nRMSE {rmse:.3f}\nMAE {mae:.3f}\nR$^2$ {r2:.2f}', transform=ax.transAxes,
            ha='left', va='top', fontsize=5)
    ax.legend(loc='lower right', frameon=False, fontsize=5, markerscale=2, handletextpad=0.2)
    ax.set_xlabel('Measured rejection (–)')
    ax.set_ylabel('Mean predicted rejection (–)')
    fig.tight_layout()
    V.savefig(fig, V.si_path('d', 'parity'), dpi=600, svg_dpi=600)
    plt.close(fig)
    print(f'{len(df)} NF10K records: {int((df.test_standard == 0).sum())} train/validation, {len(te)} test; '
          f'test RMSE {rmse:.4f}, MAE {mae:.4f}, R2 {r2:.3f}')


def grid(df, column, groups, labels, name):
    fig, axes = plt.subplots(3, 3, figsize=(12 / 2.54, 12.6 / 2.54), sharex=True, sharey=True)
    for ax, g in zip(axes.flat, groups):
        parity(ax, df[df[column] == g], title=labels.get(g, g))
    for ax in axes[-1]:
        ax.set_xlabel('Measured rejection (–)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Mean predicted\nrejection (–)')
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=6, markerscale=2.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=0.6, w_pad=0.4)
    V.savefig(fig, V.si_path('d', name), dpi=600, svg_dpi=600)
    plt.close(fig)
    rows = []
    for g in groups:
        d = df[df[column] == g]
        te = d[d['test_standard'] == 1]
        rows.append({column: labels.get(g, g), 'n_train_val': int((d.test_standard == 0).sum()), 'n_test': len(te),
                     'test_rmse': metric_text(te[TARGET], te['pred_mean'])[0] if len(te) else np.nan})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


@V.figure('si_d_by_membrane', 'PLOT D: rejection model parity per membrane')
def si_d_by_membrane():
    grid(predictions(), 'membrane', MEMBRANES, {}, 'parity_by_membrane')


@V.figure('si_d_by_solvent', 'PLOT D: rejection model parity per solvent (appdata solvents)')
def si_d_by_solvent():
    grid(predictions(), 'solvent', list(SOLVENTS_TRAIN), SOLVENTS_TRAIN, 'parity_by_solvent')


@V.figure('si_d_holdout', 'PLOT D: hold-out validation of the rejection model, errors per bin and calibration')
def si_d_holdout():
    '''Held-out NF10K records as in appdata_rejection_error_model (validation records: out-of-fold prediction of the
    fold model that did not train on them; test records: ensemble mean) and the sigma per predicted-rejection bin
    used by the TEA input generator (data/appdata/rejection_error_model).'''
    df = EM.load_held_out()
    df['bin'] = np.searchsorted(EM.BIN_EDGES, df['prediction'], side='left')
    df['error'] = df['rejection'] - df['prediction']
    model = json.load(open(EM.OUT_PATH))
    bins = sorted(df['bin'].unique())
    blabel = {0: 'R$_{pred}$ ≤ 0.90', 1: '0.90 < R$_{pred}$ ≤ 0.95', 2: 'R$_{pred}$ > 0.95'}
    bshort = {0: '≤ 0.90', 1: '0.90–0.95', 2: '> 0.95'}
    bcolor = {0: OI['blue'], 1: OI['orange'], 2: OI['bluish_green']}

    fig, axes = plt.subplots(1, 4, figsize=(18 / 2.54, 4.8 / 2.54), gridspec_kw={'width_ratios': [1, 1.25, 0.8, 1]})
    # (a) parity of the held-out predictions
    ax = axes[0]
    for split, color, lab in [('val', TRAIN_COLOR, 'Out-of-fold validation'), ('test', TEST_COLOR, 'Test (ensemble mean)')]:
        d = df[df['split'] == split]
        ax.scatter(d['rejection'], d['prediction'], s=S_POINT, lw=0, color=color, rasterized=True,
                   label=f'{lab} ({len(d)})')
    ax.plot(LIM, LIM, '--', color='0.4', lw=0.5)
    ax.set_xlim(LIM); ax.set_ylim(LIM); ax.set_aspect('equal')
    ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel('Measured rejection (–)'); ax.set_ylabel('Held-out predicted rejection (–)')
    ax.legend(loc='upper left', frameon=False, fontsize=4.5, markerscale=2, handletextpad=0.1, borderaxespad=0.2)
    m = model['metrics']['all_held_out']
    ax.text(0.97, 0.03, f"RMSE {m['rmse']:.3f}\nMAE {m['mae']:.3f}", transform=ax.transAxes, ha='right', va='bottom',
            fontsize=5)

    # (b) error distributions per bin with the Gaussian of sigma_mae (used) and sigma_rmse
    ax = axes[1]
    edges = np.linspace(-0.5, 0.5, 81)
    x = np.linspace(-0.5, 0.5, 400)
    for b in bins:
        e = df.loc[df['bin'] == b, 'error']
        dens, _ = np.histogram(e, bins=edges, density=True)
        ax.stairs(dens, edges, color=bcolor[b], lw=0.8, label=f'{bshort[b]} ({len(e)})')
        ax.plot(x, stats.norm.pdf(x, 0, model['sigma_mae'][b]), color=bcolor[b], lw=0.6, ls='--')
    ax.plot([], [], color='0.4', lw=0.6, ls='--', label='Normal, σ = MAE·√(π/2)')
    ax.set_yscale('log'); ax.set_ylim(1e-2, 1e6); ax.set_xlim(-0.5, 0.5)   # headroom for the legend
    ax.set_xlabel('Measured − predicted rejection (–)'); ax.set_ylabel('Probability density (–)')
    ax.legend(loc='upper left', frameon=False, fontsize=4.5, handlelength=1.2, borderaxespad=0.2, ncol=1,
              columnspacing=0.8, title='R$_{pred}$ (n)', title_fontsize=4.5, alignment='left')

    # (c) sigma per bin
    ax = axes[2]
    w = 0.38
    xs = np.arange(len(bins))
    ax.bar(xs - w / 2, [model['sigma_mae'][b] for b in bins], w, color=[bcolor[b] for b in bins], label='MAE·√(π/2) (used)')
    ax.bar(xs + w / 2, [model['sigma_rmse'][b] for b in bins], w, color='none', edgecolor=[bcolor[b] for b in bins],
           lw=0.7, label='RMSE')
    ax.set_xticks(xs, ['≤ 0.90', '0.90–\n0.95', '> 0.95'])
    ax.set_xlabel('Predicted rejection (–)'); ax.set_ylabel('σ of the rejection (–)')
    ax.legend(loc='upper right', frameon=False, fontsize=4.5, handlelength=1, borderaxespad=0.2)
    ax.set_ylim(0, 0.17)

    # (d) calibration: quantiles of the measured vs the sampled rejections (truncated normal, sigma_mae)
    ax = axes[3]
    q = np.linspace(0.02, 0.98, 49)
    rng = np.random.default_rng(0)
    r_max = 0.999
    for b in bins:
        g = df[df['bin'] == b]
        p = g['prediction'].to_numpy()
        s = model['sigma_mae'][b]
        sim = p + s * special.ndtri(special.ndtr(rng.standard_normal(len(p))) * special.ndtr((r_max - p) / s))
        ax.plot(np.quantile(sim, q), np.quantile(g['rejection'], q), 'o', ms=1.5, color=bcolor[b], mew=0)
    ax.plot(LIM, LIM, '--', color='0.4', lw=0.5)
    ax.set_xlim(LIM); ax.set_ylim(LIM); ax.set_aspect('equal')
    ax.set_xticks([-0.5, 0, 0.5, 1]); ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel('Sampled rejection quantile (–)'); ax.set_ylabel('Measured rejection quantile (–)')

    for ax, lab in zip(axes, 'abcd'):
        ax.text(-0.02, 1.02, lab, transform=ax.transAxes, fontweight='bold', ha='right', va='bottom')
    fig.tight_layout(w_pad=0.8)
    V.savefig(fig, V.si_path('d', 'holdout_validation'), dpi=600, svg_dpi=600)
    plt.close(fig)
    print(pd.DataFrame(model['bins']).set_index('predicted_rejection').drop(columns='bin').round(3).to_string())
    print('sigma_mae', np.round(model['sigma_mae'], 3), 'sigma_rmse', np.round(model['sigma_rmse'], 3))
