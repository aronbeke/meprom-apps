import pandas as pd
import os

folder_path = 'data/appdata/samples/unique_solutes/'
suffix = "_unique_solutes.csv"
col = 'input_solute'

dfs = []

datasets = ['fda', 'fda_i', 'surfs', 'pollutants', 'pigs', 'coconut',
            'genotoxic', 'ppps', 'catalyst', 'uspto_p', 'uspto_r', 'uspto_i', 'retro']

for ds1 in datasets:
    file_name = os.path.join(folder_path, ds1 + suffix)
    df = pd.read_csv(file_name)
    dfs.append(df)

big_df = pd.concat(dfs, ignore_index=True)
big_df = big_df.drop_duplicates()

# Read permeance data

perm_df = pd.read_csv("data/appdata/permeance_data.csv", index_col=0)
solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']

solvent_spelling = {
    'Water': 'Water',
    'Acetone': 'Acetone',
    'Acetonitrile': 'Acetonitrile',
    'Ethanol': 'Ethanol',
    'Methanol': 'Methanol',
    'Dimethyl formamide': 'Dimethylformamide',
    'Ethyl acetate': 'Ethyl acetate',
    'Methyl tetrahydrofuran': '2-Methyltetrahydrofuran',
    'Toluene': 'Toluene'
}

combinations = {}

for solvent in solvents:
    valid_membranes = perm_df[perm_df[solvent_spelling[solvent]].notna()].index.tolist()
    combinations[solvent] = valid_membranes

pressure = 30
temperature = 20
process_configuration = 'CF'

# FIGURE OUT DIFFERENT SPELLING OF SOLVENTS

for sol in solvents:
    records = []
    for mem in combinations[sol]:
        for smiles in big_df[col]:
            perm = perm_df.loc[mem, solvent_spelling[sol]]
            records.append({'membrane': mem, 'solvent': solvent_spelling[sol], 'solute_smiles': smiles, 'secondary_solute_smiles': smiles, 'secondary_solute_ratio': 0.5, 'pressure': pressure, 'temperature': temperature, 'process_configuration': process_configuration, 'permeance': perm})
    records_df = pd.DataFrame(records)
    records_df.to_csv('data/appdata/rejection/input/'+sol+'_input.csv')
