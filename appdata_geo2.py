import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from scipy.spatial.distance import cdist

### GOAL:
# 1. create a combined dataframe of all molecules with 3D shape descriptors
# 2. fit PCA on the combined data
# 3. save PCA LV values to this dataframe
# 4. compute pairwise distances for separation molecule-pairs using different metrics, save to TEA results files

datasets = ['fda', 'fda_i','genotoxic', 'retro', 'catalyst', 'coconut', 'pollutants', 'surfs', 'ppps', 'pigs', 'uspto_p', 'uspto_r', 'uspto_i']
dataset_pairs = [
    ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'),
    ('uspto_p', 'genotoxic'), ('uspto_p', 'uspto_r'), ('uspto_p', 'catalyst'), ('uspto_p', 'uspto_i'),
    ('coconut', 'pollutants'), ('coconut', 'surfs'), ('coconut', 'ppps'),
    ('pigs', 'pollutants'), ('pigs', 'surfs'), ('pigs', 'ppps')
]
sims = ['low', 'average', 'high']

dfs = []
for dset in datasets:
    file_path = f'results_appdata/geo/{dset}_geo_stats.csv'
    dset_stats = pd.read_csv(file_path)
    dset_stats = dset_stats.drop_duplicates(subset="solute_smiles", keep="first")
    dset_stats['source_dataset'] = dset  # add a column to identify dataset
    dfs.append(dset_stats)

combined_df = pd.concat(dfs, ignore_index=True)
combined_df = combined_df.drop_duplicates(subset="solute_smiles", keep="first")

# Fit PCA on combined data
features = combined_df[['NPR1','NPR2','RoG','Asphericity','Eccentricity',
                        'InertialShapeFactor','SpherocityIndex']].values

scaler = StandardScaler().fit(features)
Xz = scaler.transform(features)
pca = PCA(n_components=2, svd_solver='full')  # or 0.95 components -> keep 95% variance
Xp = pca.fit_transform(Xz)

combined_df['PCA1'] = Xp[:, 0]
combined_df['PCA2'] = Xp[:, 1]

combined_df.to_csv('results_appdata/geo/combined_geo_stats_with_pca.csv', index=False)


def compute_distances(df):
    solute_1_PCA = df[['PCA1_solute_1','PCA2_solute_1']].values
    solute_2_PCA = df[['PCA1_solute_2','PCA2_solute_2']].values

    eucl = np.linalg.norm(solute_1_PCA - solute_2_PCA, axis=1)  # one value per row
    return {'euclidean_dist_pca': eucl}


for (dset1, dset2) in dataset_pairs:
    pair_dfs = []
    for sim in sims:
        file_path = f'data/appdata/samples/sampled_pairs_by_similarity/{dset1}_{dset2}_{sim}_similarity_samples.csv'
        file_df = pd.read_csv(file_path)
        pair_dfs.append(file_df)
    combined_pair_df = pd.concat(pair_dfs, ignore_index=True)
    solute_1_col = f'input_solute_{dset1}'
    solute_2_col = f'input_solute_{dset2}'

    # Merge PCA1 and PCA2 for both solutes
    merged_df = combined_pair_df.merge(
        combined_df[['solute_smiles', 'PCA1', 'PCA2']],
        left_on=solute_1_col,
        right_on='solute_smiles',
        how='left'
    ).rename(columns={'PCA1': 'PCA1_solute_1', 'PCA2': 'PCA2_solute_1'}).drop(columns=['solute_smiles'])

    merged_df = merged_df.merge(
        combined_df[['solute_smiles', 'PCA1', 'PCA2']],
        left_on=solute_2_col,
        right_on='solute_smiles',
        how='left'
    ).rename(columns={'PCA1': 'PCA1_solute_2', 'PCA2': 'PCA2_solute_2'}).drop(columns=['solute_smiles'])

    distances = compute_distances(merged_df)
    merged_df['euclidean_dist_pca'] = distances['euclidean_dist_pca']

    output_file = f'results_appdata/geo/{dset1}_{dset2}_tanimoto_and_geo_distance.csv'
    merged_df.to_csv(output_file, index=False)
