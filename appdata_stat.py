import pandas as pd
import numpy as np
import model.appdata_vis
from rdkit import Chem

suffix = '_10_to_1000'
#suffix = ''

# Delete ionic smiles rows

solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']
dataset_pairs = [ ('fda', 'retro'), ('uspto_p','uspto_r')]
smiles_cols = ['solute_smiles_1','solute_smiles_2']

def is_ionic(smiles):
    """Return True if molecule has non-zero total formal charge."""
    if pd.isna(smiles):
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return Chem.GetFormalCharge(mol) != 0


for dset1, dset2 in dataset_pairs:
    for sol in solvents:
        path = f'results_appdata/tea/{dset1}_{dset2}_{sol}{suffix}_results.csv'
        df = pd.read_csv(path)

        n_before = len(df)

        # build mask: True if ANY smiles column is ionic
        ionic_mask = False
        for col in smiles_cols:
            ionic_mask = ionic_mask | df[col].apply(is_ionic)

        n_deleted = ionic_mask.sum()

        # drop ionic rows
        df = df.loc[~ionic_mask].reset_index(drop=True)

        print(
            f'{dset1}-{dset2} | {sol}: '
            f'deleted {n_deleted} / {n_before} rows'
        )

        # optionally overwrite file
        df.to_csv(path, index=False)


# Process rest


solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']
dataset_pairs = [ ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'),('fda', 'fda_i'), ('uspto_p','genotoxic'), ('uspto_p','uspto_r'), ('uspto_p','catalyst'),
                 ('uspto_p', 'uspto_i'),('coconut','pollutants'), ('coconut','surfs'), ('coconut','ppps'), ('pigs','pollutants'), ('pigs','surfs'), ('pigs','ppps')]

for dset1, dset2 in dataset_pairs:
    dfs = []
    for sol in solvents:
        df = pd.read_csv(f'results_appdata/tea/{dset1}_{dset2}_{sol}{suffix}_results.csv')
        dfs.append(df)
    agg_df = pd.concat(dfs,ignore_index=True)
    agg_df.to_csv(f'results_appdata/tea_aggregated/{dset1}_{dset2}{suffix}_results.csv')

csv_paths = []
labels = []
for dset1, dset2 in dataset_pairs:
    for sol in solvents:
        csv_paths.append(f'results_appdata/tea/{dset1}_{dset2}_{sol}{suffix}_results.csv')
        labels.append(dset1 + '_' + dset2 + '_' + sol)

output_path = f'results_appdata/tea_statistics/statistics_by_solvent_and_combo{suffix}.csv'

model.appdata_vis.ternary_statistics(csv_list=csv_paths, output_path=output_path, id_list=labels)

csv_paths = []
labels = []
for dset1, dset2 in dataset_pairs:
    csv_paths.append(f'results_appdata/tea_aggregated/{dset1}_{dset2}{suffix}_results.csv')
    labels.append(dset1 + '_' + dset2)

output_path = f'results_appdata/tea_statistics/statistics_by_combo{suffix}.csv'

model.appdata_vis.ternary_statistics(csv_list=csv_paths, output_path=output_path, id_list=labels)
