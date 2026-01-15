import numpy as np
import pandas as pd
import model.energetics
import sys


def generator_func(dset1,dset2):
    # HANDLE EVERYTHING IN SI AND MOLAR CONCENTRATION IN FINAL CSV

    Rg = 8.314 # J/molK
    T = 293 # K
    dp = 30 # bar
    standard_solute_density = 1300 # kg/m3

    dataset_pairs = [(dset1, dset2)]


    # solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', "Water"]
    solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', "Water"]
    solvent_smi = {
        'Acetone': 'CC(C)=O',
        'Acetonitrile': 'N#CC',
        'Ethanol': 'CCO',
        'Methanol': 'CO',
        'Dimethyl formamide': 'O=CN(C)C',
        'Ethyl acetate': 'CC(OCC)=O',
        'Methyl tetrahydrofuran': 'CC1CCCO1',
        'Toluene': 'CC1=CC=CC=C1',
        "Water": "O"
    }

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

    similarity_levels = ['high','low','average']

    perm_df = pd.read_csv("data/appdata/permeance_data.csv", index_col=0)
    solvent_df = pd.read_csv("data/appdata/solvents_appcat.csv", index_col=0)

    solubility_dfs = {}
    for sol in solvents:
        df = pd.read_csv(f'data/appdata/solubility/output/all_{solvent_smi[sol]}_result_stripped.csv')
        solubility_dfs[sol] = df

    heptane_extractor_df = pd.read_csv('data/appdata/solubility/output/all_CCCCCCC_result_stripped.csv')
    solubility_dfs['Heptane'] = heptane_extractor_df

    sol_col1 = 'input_solute'
    solv_col1 = 'input_solvent'
    sol_col2= 'input_solute'
    solv_col2 = 'input_solvent'

    ###

    target_path = 'data/appdata/tea_samples/'

    combinations = {}
    for solvent in solvents:
        valid_membranes = perm_df[perm_df[solvent_spelling[solvent]].notna()].index.tolist()
        combinations[solvent] = valid_membranes

    for dset1, dset2 in dataset_pairs:

        dfs = []
        for similarity_level in similarity_levels:
            file_path = 'data/appdata/samples/sampled_pairs_by_similarity/'+dset1+'_'+dset2+'_'+similarity_level+'_similarity_samples.csv'
            df = pd.read_csv(file_path)
            df['similarity_level'] = similarity_level
            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=True)

        for solvent in solvents:

            records = []

            membranes = combinations[solvent]
            solvent_smi = solvent_df.loc[solvent,'solvent_smiles']
            extractor_solvent = solvent_df.loc[solvent,'extractor']
            extractor_solvent_smi = solvent_df.loc[extractor_solvent,'solvent_smiles']
            solvent_viscosity = solvent_df.loc[solvent,'viscosity']
            solvent_density = solvent_df.loc[solvent,'density']

            dset1_sol_sources = []
            if dset1 not in ['uspto_r', 'uspto_p', 'retro', 'uspto_i', 'fda_i'] and solvent != 'Water':
                dset1_sol_sources.append(pd.read_csv('data/appdata/solute_solvent_combinations/'+dset1+'_solute_solvent_combinations_sampled.csv'))
            dset1_sol_sources.append(solubility_dfs[solvent])

            dset2_sol_sources = []
            if dset2 not in ['uspto_r', 'uspto_p', 'retro', 'uspto_i', 'fda_i'] and solvent != 'Water':
                dset2_sol_sources.append(pd.read_csv('data/appdata/solute_solvent_combinations/'+dset2+'_solute_solvent_combinations_sampled.csv'))
            dset2_sol_sources.append(solubility_dfs[solvent])

            ext_df = solubility_dfs[extractor_solvent]
            
            rejections_df = pd.read_csv('data/appdata/rejection/output/'+solvent+'_predicted.csv')
            rejection_lookup = rejections_df.set_index(['membrane', 'solute_smiles'])['mcmpnn_rejection_mean_predicted'].to_dict()

            for idx, row in combined_df.iterrows():
                solute_smiles_1 = row['input_solute_'+dset1]
                solute_smiles_2 = row['input_solute_'+dset2]

                rejection_selectivities = {}
                rejection_1 = {}
                rejection_2 = {}
                for mem in membranes:
                    rej1 = rejection_lookup.get((mem, solute_smiles_1), None)
                    rej2 = rejection_lookup.get((mem, solute_smiles_2), None)
                    if rej1 is None or rej2 is None:
                        continue
                    rej_sel = (1 - rej2) / (1 - rej1 + 1e-5)
                    rejection_selectivities[mem] = rej_sel
                    rejection_1[mem] = rej1
                    rejection_2[mem] = rej2

                membrane = max(rejection_selectivities, key=rejection_selectivities.get)
                solute_rejection_1 = rejection_1[membrane]
                solute_rejection_2 = rejection_2[membrane]

                permeance = perm_df.loc[membrane, solvent_spelling[solvent]] * 1e-8 * (1/3600) # From LMHbar to m3/m2sPa

                solute_solubility_1 = None
                for df in dset1_sol_sources:
                    df1 = df.loc[
                        (df[sol_col1] == solute_smiles_1) &
                        (df[solv_col1] == solvent_smi),
                        'solubility'
                    ].dropna()
                    if not df1.empty:
                        solute_solubility_1 = df1.iloc[0] * 1000  # convert to mol/m3
                        break
                if solute_solubility_1 is None:
                    print(f"Solubility not found for {solute_smiles_1} in {solvent_smi}")
                    continue

                solute_solubility_2 = None
                for df in dset2_sol_sources:
                    df2 = df.loc[
                        (df[sol_col2] == solute_smiles_2) &
                        (df[solv_col2] == solvent_smi),
                        'solubility'
                    ].dropna()
                    if not df2.empty:
                        solute_solubility_2 = df2.iloc[0] * 1000  # convert to mol/m3
                        break
                if solute_solubility_2 is None:
                    print(f"Solubility not found for {solute_smiles_2} in {solvent_smi}")
                    continue
                
                match = ext_df[ext_df['input_solute'] == solute_smiles_1]
                if match.empty:
                    print(f"Extractor solubility missing for {solute_smiles_1}")
                    continue
                solute_extractor_solubility_1 = match['solubility'].iloc[0] * 1000 # mol/m3

                match = ext_df[ext_df['input_solute'] == solute_smiles_2]
                if match.empty:
                    print(f"Extractor solubility missing for {solute_smiles_2}")
                    continue
                solute_extractor_solubility_2 = match['solubility'].iloc[0] * 1000 # mol/m3

                solute_mw_1 = model.energetics.molar_mass_from_smiles(solute_smiles_1)  # kg/mol
                solute_mw_2 = model.energetics.molar_mass_from_smiles(solute_smiles_2)  # kg/mol

                solute_molar_volume_1 = solute_mw_1/standard_solute_density
                solute_molar_volume_2 = solute_mw_2/standard_solute_density

                solute_permeance_1 = model.energetics.solute_permeance_from_rejection(solute_rejection_1, solute_molar_volume_1, permeance, dp * 1e5)
                solute_permeance_2 = model.energetics.solute_permeance_from_rejection(solute_rejection_2, solute_molar_volume_2, permeance, dp * 1e5)

                record = { # all SI
                    'solute_smiles_1': solute_smiles_1,
                    'solute_smiles_2': solute_smiles_2,
                    'solvent': solvent,
                    'membrane': membrane,
                    'solvent_smiles': solvent_smi,
                    'solvent_viscosity': solvent_viscosity, #Pas
                    'solvent_density': solvent_density, # kg/m3
                    'extractor_solvent': extractor_solvent, 
                    'extractor_solvent_smiles': extractor_solvent_smi,
                    'permeance': permeance,  # m3/m2sPa
                    'solute_diffusivity_1': model.energetics.diffusivity_from_smiles(solute_smiles_1, solvent_viscosity, T=T), # SI
                    'solute_diffusivity_2': model.energetics.diffusivity_from_smiles(solute_smiles_2, solvent_viscosity, T=T), # SI
                    'solute_density_1': standard_solute_density, # kg/m3,
                    'solute_density_2': standard_solute_density, # kg/m3,
                    'solute_mw_1': solute_mw_1, # kg/mol
                    'solute_mw_2': solute_mw_2, # kg/mol
                    'solute_solubility_1': solute_solubility_1, # mol /m3
                    'solute_solubility_2': solute_solubility_2, # mol /m3
                    'solute_extractor_solubility_1': solute_extractor_solubility_1, # mol /m3
                    'solute_extractor_solubility_2': solute_extractor_solubility_2, # mol /m3
                    'solute_rejection_1': solute_rejection_1,
                    'solute_rejection_2': solute_rejection_2,
                    'similarity': row['similarity'],
                    'similarity_level': row['similarity_level'],
                    'solute_molar_volume_1': solute_molar_volume_1, # SI
                    'solute_molar_volume_2': solute_molar_volume_2, # SI
                    'solute_permeance_1': solute_permeance_1, # SI
                    'solute_permeance_2': solute_permeance_2, # SI
                }

                records.append(record)

            records_df = pd.DataFrame(records)
            file_name = dset1 + '_' + dset2 + '_' + solvent + '.csv'
            if not records_df.empty:
                records_df.to_csv(target_path + file_name, index=False)
            else:
                print(f"No valid records for {dset1}-{dset2}-{solvent}, skipping.")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python appdata_tea_input_generator.py <dset1> <dset2>")
        sys.exit(1)

    dset1 = sys.argv[1]
    dset2 = sys.argv[2]

    generator_func(dset1=dset1, dset2=dset2)
