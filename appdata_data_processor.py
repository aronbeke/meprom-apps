import pandas as pd

#appdata_df = pd.read_parquet('data/appdata/applications_data_filtered_corrected.parquet')
appdata_df = pd.read_pickle('data/appdata/merged_solubility_with_conservative.pickle')

appdata_df = appdata_df.drop_duplicates()

print(appdata_df.columns)
# Index(['index', 'input_solute', 'input_solvent', 'solvent_name', 'membrane',
#        'rejection', 'dataset', 'corrected_rejections', 'solute', 'solvent',
#        'dG_solv_298 [kcal/mol]', 'stdev_dG_solv_298 [kcal/mol]',
#        'dG_solv_aq_298 [kcal/mol]', 'stdev_dG_solv_aq_298 [kcal/mol]',
#        'logS_aq_298 [log10(mol/L)]', 'stdev_logS_aq_298 [log10(mol/L)]',
#        'logS_298_from_aq [log10(mol/L)]',
#        'stdev_logS_298_from_aq [log10(mol/L)]', 'logK_298 [log10(-)]',
#        'stdev_logK_298 [log10(-)]', 'logK_aq_298 [log10(-)]',
#        'stdev_logK_aq_298 [log10(-)]', 'error', 'mols', 'mw', 'solubility',
#        'solubility_mass', 'conservative_solubility',
#        'conservative_solubility_mass'],
#       dtype='object')

# Function to process the dataset
def create_solute_solvent_combinations(appdata_df):
    # Get unique datasets
    datasets = appdata_df['dataset'].unique()
    
    # Iterate through each dataset
    for dataset in datasets:
        # Filter the dataframe for the current dataset
        df_filtered = appdata_df[appdata_df['dataset'] == dataset]
        
        # Get unique combinations of 'input_solute' and 'input_solvent'
        combinations = df_filtered[['input_solute', 'input_solvent']].drop_duplicates()
        
        # Merge with the required columns to get solubility and other values
        merged_df = pd.merge(combinations, df_filtered[['input_solute', 'input_solvent', 'logS_aq_298 [log10(mol/L)]', 'logS_298_from_aq [log10(mol/L)]',
                                                       'logK_298 [log10(-)]', 'logK_aq_298 [log10(-)]', 'solvent_name', 'solubility', 'conservative_solubility', ]], 
                             on=['input_solute', 'input_solvent'], how='left')
        
        # Drop duplicates in case of redundant rows
        merged_df = merged_df.drop_duplicates()
        
        # Save the result to a CSV file named after the dataset
        merged_df.to_csv(f'data/appdata/solute_solvent_combinations/{dataset}_solute_solvent_combinations.csv', index=False)

# Assuming appdata_df is your DataFrame
create_solute_solvent_combinations(appdata_df)

appdata_df['solute_smiles'] = appdata_df['full_smiles'].str.replace(r'\.[^\.]*$', '', regex=True)
appdata_df = appdata_df.drop_duplicates()

solvents = appdata_df['solvent_name'].unique().tolist()
membranes = appdata_df['membrane'].unique().tolist()

print(len(appdata_df))
print(len(appdata_df['solute_smiles'].unique()))