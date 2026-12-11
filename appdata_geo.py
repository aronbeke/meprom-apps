"""3D shape descriptors and shape-based distances for the sampled separation pairs.

Merged replacement for the former appdata_geo.py (per-dataset descriptors) and
appdata_geo2.py (PCA + pairwise distances).

Steps
1. descriptors: for every unique solute in data/appdata/samples/unique_solutes/,
   embed conformers (ETKDGv3), optimize them, pick the lowest-energy conformer and
   compute NPR1, NPR2, RoG, Asphericity, Eccentricity, InertialShapeFactor and
   SpherocityIndex. Each SMILES is computed once even if it occurs in several
   datasets, and results are cached in results_appdata/geo/geo_descriptor_cache.csv
   so reruns only compute new SMILES.
   -> results_appdata/geo/{dataset}_geo_stats.csv
2. distances: fit a StandardScaler + 2-component PCA on all unique solutes and
   compute the PCA-space Euclidean distance for every pair in
   data/appdata/samples/{d1}_{d2}_samples.csv.
   -> results_appdata/geo/combined_geo_stats_with_pca.csv
   -> results_appdata/geo/{d1}_{d2}_tanimoto_and_geo_distance.csv
3. drivers: per pair, Spearman rank correlations of the predicted log rejection selectivity (TEA results,
   Acetonitrile, per solute pair median over the uncertainty samples) with |log MW ratio|, Tanimoto similarity
   and the geometric distance, raw and partial (Tanimoto at fixed MW ratio; geometry at fixed MW ratio and
   Tanimoto). Needs the TEA results; skipped with a message if they are not available.
   -> results_appdata/geo/rejection_driver_correlations.csv   (main figure 2b)

Usage
    python appdata_geo.py [all|descriptors|distances|drivers] [--n-processes N]
                          [--datasets fda retro ...] [--n-conf 10] [--recompute]
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D

RDLogger.DisableLog('rdApp.*')

DATASETS = ['fda', 'fda_i', 'genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants',
            'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']
DATASET_PAIRS = [
    ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
    ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
    ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
    ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps'),
]
FEATURES = ['NPR1', 'NPR2', 'RoG', 'Asphericity', 'Eccentricity',
            'InertialShapeFactor', 'SpherocityIndex']

SAMPLES_DIR = Path('data/appdata/samples')
UNIQUE_DIR = SAMPLES_DIR / 'unique_solutes'
THRESHOLDS_FILE = SAMPLES_DIR / 'similarity_thresholds_33_66.csv'
OUT_DIR = Path('results_appdata/geo')
CACHE_FILE = OUT_DIR / 'geo_descriptor_cache.csv'
DRIVERS_FILE = OUT_DIR / 'rejection_driver_correlations.csv'
DRIVER_SOLVENT = 'Acetonitrile'

SEED = 42
EMBED_TIMEOUT_S = 60  # per embedding attempt; only honoured by RDKit versions that support it


# ----------------------------------------------------------------------
# Conformers and descriptors
# ----------------------------------------------------------------------

def _embed(mol, n_conf):
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED   # reproducible conformers
    params.numThreads = 1      # parallelism is across molecules (process pool)
    if hasattr(params, 'timeout'):
        params.timeout = EMBED_TIMEOUT_S
    cids = [c for c in AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params) if c >= 0]
    if not cids:
        # Large / strained molecules: random-coordinate embedding is far more robust
        params.useRandomCoords = True
        mol.RemoveAllConformers()
        cids = [c for c in AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params) if c >= 0]
    if not cids:
        mol.RemoveAllConformers()
    return cids


def _optimize(mol):
    """Optimize all conformers with ONE force field and return per-conformer energies.

    MMFF94 if parameters exist for every atom, otherwise UFF, otherwise no optimization.
    Using a single force field per molecule keeps energies comparable across conformers.
    """
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
            return 'MMFF94', [e for _, e in res]
        if AllChem.UFFHasAllMoleculeParams(mol):
            res = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
            return 'UFF', [e for _, e in res]
    except Exception:
        pass
    return 'none', None


def compute_descriptors(args):
    """Worker: SMILES -> descriptor dict (with status) for the lowest-energy conformer."""
    smiles, n_conf = args
    row = {'solute_smiles': smiles, **{f: np.nan for f in FEATURES},
           'force_field': None, 'n_conformers': 0, 'status': 'ok'}
    try:
        if '.' in smiles:
            row['status'] = 'multicomponent'
            return row
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            row['status'] = 'invalid_smiles'
            return row
        mol = Chem.AddHs(mol)
        cids = _embed(mol, n_conf)
        if not cids:
            row['status'] = 'embedding_failed'
            return row
        ff, energies = _optimize(mol)
        conf_ids = [c.GetId() for c in mol.GetConformers()]
        if energies is not None and len(energies) == len(conf_ids):
            cid = conf_ids[int(np.argmin(energies))]
        else:
            cid = conf_ids[0]
        row.update(
            NPR1=Descriptors3D.NPR1(mol, confId=cid),
            NPR2=Descriptors3D.NPR2(mol, confId=cid),
            RoG=Descriptors3D.RadiusOfGyration(mol, confId=cid),
            Asphericity=Descriptors3D.Asphericity(mol, confId=cid),
            Eccentricity=Descriptors3D.Eccentricity(mol, confId=cid),
            InertialShapeFactor=Descriptors3D.InertialShapeFactor(mol, confId=cid),
            SpherocityIndex=Descriptors3D.SpherocityIndex(mol, confId=cid),
            force_field=ff, n_conformers=len(cids),
        )
    except Exception as exc:  # never let one molecule kill the pool
        row['status'] = f'error: {type(exc).__name__}'
    return row


def load_unique_solutes(datasets):
    return {d: pd.read_csv(UNIQUE_DIR / f'{d}_unique_solutes.csv')['input_solute']
                 .dropna().astype(str).unique().tolist()
            for d in datasets}


def run_descriptors(datasets, n_processes, n_conf, recompute):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    solutes = load_unique_solutes(datasets)
    all_smiles = sorted(set().union(*solutes.values()))

    cache = pd.DataFrame()
    if CACHE_FILE.exists() and not recompute:
        cache = pd.read_csv(CACHE_FILE).drop_duplicates('solute_smiles', keep='last')
    done = set(cache['solute_smiles']) if not cache.empty else set()
    todo = [s for s in all_smiles if s not in done]
    print(f'{len(all_smiles)} unique SMILES over {len(datasets)} datasets; '
          f'{len(all_smiles) - len(todo)} cached, {len(todo)} to compute '
          f'with {n_processes} processes')

    new_rows = []
    if todo:
        # Largest molecules first so the slowest tasks don't end up as stragglers
        todo.sort(key=len, reverse=True)
        flush_every = 500
        with Pool(n_processes) as pool:
            for i, row in enumerate(pool.imap_unordered(
                    compute_descriptors, [(s, n_conf) for s in todo], chunksize=4), 1):
                new_rows.append(row)
                if i % flush_every == 0 or i == len(todo):
                    cache = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
                    cache.to_csv(CACHE_FILE, index=False)
                    new_rows = []
                    print(f'  {i}/{len(todo)} done', flush=True)

    cache = cache.drop_duplicates('solute_smiles', keep='last').set_index('solute_smiles')
    print('Status counts:', cache.loc[all_smiles, 'status'].value_counts().to_dict())

    for dset, smiles in solutes.items():
        stats = cache.loc[smiles]
        stats = stats[stats['status'] == 'ok'][FEATURES].reset_index()
        stats.to_csv(OUT_DIR / f'{dset}_geo_stats.csv', index=False)
        print(f'  {dset}: {len(stats)}/{len(smiles)} solutes with descriptors')


# ----------------------------------------------------------------------
# PCA and pairwise distances
# ----------------------------------------------------------------------

def classify_similarity(similarity, low_threshold, high_threshold):
    """Same classification as appdata_tea_input_generator.classify_similarity."""
    similarity = np.asarray(similarity, dtype=float)
    levels = np.where(similarity < low_threshold, 'low',
                      np.where(similarity < high_threshold, 'average', 'high')).astype(object)
    levels[~np.isfinite(similarity)] = None
    return levels


def get_similarity_thresholds(thr_df, dset1, dset2):
    for combination in (f'{dset1}_{dset2}', f'{dset2}_{dset1}'):
        match = thr_df[thr_df['combination'] == combination]
        if not match.empty:
            return float(match.iloc[0]['low_threshold']), float(match.iloc[0]['high_threshold'])
    raise ValueError(f'No thresholds found for combination: {dset1}, {dset2}')


def run_distances(datasets):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    dfs = []
    for dset in datasets:
        df = pd.read_csv(OUT_DIR / f'{dset}_geo_stats.csv')
        df = df.drop_duplicates(subset='solute_smiles', keep='first')
        df['source_dataset'] = dset
        dfs.append(df)
    # One row per (dataset, solute) so every dataset keeps all its solutes in the PCA plot ...
    combined_df = pd.concat(dfs, ignore_index=True)

    # ... but fit scaler/PCA on unique molecules so shared solutes are not over-weighted
    unique_df = combined_df.drop_duplicates(subset='solute_smiles', keep='first')
    scaler = StandardScaler().fit(unique_df[FEATURES].values)
    pca = PCA(n_components=2, svd_solver='full').fit(scaler.transform(unique_df[FEATURES].values))
    print('PCA explained variance ratio:', np.round(pca.explained_variance_ratio_, 3))

    Xp = pca.transform(scaler.transform(combined_df[FEATURES].values))
    combined_df['PCA1'], combined_df['PCA2'] = Xp[:, 0], Xp[:, 1]
    combined_df.to_csv(OUT_DIR / 'combined_geo_stats_with_pca.csv', index=False)

    pca_lookup = combined_df.drop_duplicates('solute_smiles').set_index('solute_smiles')[['PCA1', 'PCA2']]
    thr_df = pd.read_csv(THRESHOLDS_FILE)

    for dset1, dset2 in DATASET_PAIRS:
        if dset1 not in datasets or dset2 not in datasets:
            continue
        pair_df = pd.read_csv(SAMPLES_DIR / f'{dset1}_{dset2}_samples.csv')
        col1, col2 = f'input_solute_{dset1}', f'input_solute_{dset2}'

        low_thr, high_thr = get_similarity_thresholds(thr_df, dset1, dset2)
        pair_df['similarity_level'] = classify_similarity(pair_df['similarity'], low_thr, high_thr)

        p1 = pca_lookup.reindex(pair_df[col1]).to_numpy()
        p2 = pca_lookup.reindex(pair_df[col2]).to_numpy()
        pair_df['PCA1_solute_1'], pair_df['PCA2_solute_1'] = p1[:, 0], p1[:, 1]
        pair_df['PCA1_solute_2'], pair_df['PCA2_solute_2'] = p2[:, 0], p2[:, 1]
        pair_df['euclidean_dist_pca'] = np.linalg.norm(p1 - p2, axis=1)

        out = OUT_DIR / f'{dset1}_{dset2}_tanimoto_and_geo_distance.csv'
        pair_df.to_csv(out, index=False)
        n_missing = pair_df['euclidean_dist_pca'].isna().sum()
        print(f'  {dset1}-{dset2}: {len(pair_df)} pairs, {n_missing} without distance -> {out}')


# ----------------------------------------------------------------------
# Rejection-selectivity drivers (MW ratio, Tanimoto similarity, geometric distance)
# ----------------------------------------------------------------------


def rejection_driver_data(dset1, dset2, solvent=DRIVER_SOLVENT):
    '''
    Per solute pair: median log rejection selectivity over the uncertainty samples (TEA results of one solvent),
    Tanimoto similarity, geometric (PCA) Euclidean distance and MW ratio (solute 1 / solute 2).
    '''
    import appdata_vis_common as V
    from rdkit.Chem import Descriptors
    df = V.read_tea(f'results_appdata/tea/{dset1}_{dset2}_{solvent}{V.TEA_SUFFIX}_results.csv',
                    usecols=['solute_smiles_1', 'solute_smiles_2', 'solute_rejection_1', 'solute_rejection_2'])
    df = df[(df['solute_rejection_1'] != 1) & (df['solute_rejection_2'] != 1)]
    p1, p2 = 1 - df['solute_rejection_1'], 1 - df['solute_rejection_2']
    with np.errstate(divide='ignore', invalid='ignore'):
        df = df.assign(log_rejsel=np.log10(np.maximum(p1 / p2, p2 / p1)))
    df = df.groupby(['solute_smiles_1', 'solute_smiles_2'], as_index=False)['log_rejsel'].median()
    geo = pd.read_csv(OUT_DIR / f'{dset1}_{dset2}_tanimoto_and_geo_distance.csv').drop_duplicates(
        subset=[f'input_solute_{dset1}', f'input_solute_{dset2}'])
    mw = {}

    def mol_weight(smiles):
        if smiles not in mw:
            mol = Chem.MolFromSmiles(smiles)
            mw[smiles] = Descriptors.MolWt(mol) if mol is not None else np.nan
        return mw[smiles]
    geo['MW_ratio'] = geo[f'input_solute_{dset1}'].map(mol_weight) / geo[f'input_solute_{dset2}'].map(mol_weight)
    geo = geo.merge(df, left_on=[f'input_solute_{dset1}', f'input_solute_{dset2}'],
                    right_on=['solute_smiles_1', 'solute_smiles_2'], how='inner')
    return geo.dropna(subset=['log_rejsel', 'similarity', 'MW_ratio', 'euclidean_dist_pca'])


def _partial_spearman(d, x, ctrl):
    '''Partial Spearman correlation of d.y and d[x] given the ctrl columns (Pearson of the rank residuals).'''
    r = d[['y', x] + ctrl].rank()
    A = np.column_stack([np.ones(len(r))] + [r[c].to_numpy() for c in ctrl])
    res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return np.corrcoef(res(r['y'].to_numpy()), res(r[x].to_numpy()))[0, 1]


def run_drivers(pairs=DATASET_PAIRS):
    '''
    Spearman correlations with the log rejection selectivity per pair -> DRIVERS_FILE:
      rho_mw (|log MW ratio|), rho_tan, rho_geo (raw), rho_tan_mw (Tanimoto | MW), rho_geo_mw (geometry | MW),
      rho_geo_mw_tan (geometry | MW, Tanimoto), rho_mw_tan (|log MW ratio| vs Tanimoto).
    '''
    try:
        import appdata_vis_common as V
    except ImportError as err:
        print(f'drivers: skipped ({err}); run "python appdata_geo.py drivers" in the analysis environment')
        return None
    rows = []
    for d1, d2 in pairs:
        tea = f'results_appdata/tea/{d1}_{d2}_{DRIVER_SOLVENT}{V.TEA_SUFFIX}_results.csv'
        if not os.path.exists(tea):
            print(f'  drivers: {d1}-{d2} skipped, no TEA results ({tea})')
            continue
        d = rejection_driver_data(d1, d2)
        d = d.assign(y=d['log_rejsel'], mw=np.abs(np.log10(d['MW_ratio'])), sim=d['similarity'],
                     geo=d['euclidean_dist_pca'])
        sp = lambda a, b: d[a].corr(d[b], method='spearman')
        rows.append(dict(pair=V.pair_id(d1, d2), label=V.pair_label(d1, d2), n=len(d), rho_mw=sp('y', 'mw'),
                         rho_tan=sp('y', 'sim'), rho_geo=sp('y', 'geo'),
                         rho_tan_mw=_partial_spearman(d, 'sim', ['mw']),
                         rho_geo_mw=_partial_spearman(d, 'geo', ['mw']),
                         rho_geo_mw_tan=_partial_spearman(d, 'geo', ['mw', 'sim']), rho_mw_tan=sp('mw', 'sim')))
        print(f'  drivers: {d1}-{d2}: n = {len(d)}, rho |log MW| {rows[-1]["rho_mw"]:+.2f}, '
              f'Tanimoto | MW {rows[-1]["rho_tan_mw"]:+.2f}, geometry | MW, Tanimoto {rows[-1]["rho_geo_mw_tan"]:+.2f}')
    if not rows:
        print('drivers: no TEA results found, nothing written')
        return None
    out = pd.DataFrame(rows)
    out.to_csv(DRIVERS_FILE, index=False)
    print(f'drivers -> {DRIVERS_FILE}')
    return out


# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', nargs='?', default='all', choices=['all', 'descriptors', 'distances', 'drivers'])
    parser.add_argument('--n-processes', type=int,
                        default=int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1)))
    parser.add_argument('--datasets', nargs='+', default=DATASETS, choices=DATASETS)
    parser.add_argument('--n-conf', type=int, default=10, help='conformers per molecule')
    parser.add_argument('--recompute', action='store_true', help='ignore the descriptor cache')
    args = parser.parse_args()

    if args.step in ('all', 'descriptors'):
        run_descriptors(args.datasets, args.n_processes, args.n_conf, args.recompute)
    if args.step in ('all', 'distances'):
        run_distances(args.datasets)
    if args.step in ('all', 'drivers'):
        run_drivers()


if __name__ == '__main__':
    main()
