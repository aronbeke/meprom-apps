import pandas as pd

# #appdata_df = pd.read_parquet('data/appdata/applications_data_filtered_corrected.parquet')
# appdata_df = pd.read_pickle('data/appdata/merged_solubility_with_conservative.pickle')

# appdata_df = appdata_df.drop_duplicates()

# print(appdata_df.columns)
# # Index(['index', 'input_solute', 'input_solvent', 'solvent_name', 'membrane',
# #        'rejection', 'dataset', 'corrected_rejections', 'solute', 'solvent',
# #        'dG_solv_298 [kcal/mol]', 'stdev_dG_solv_298 [kcal/mol]',
# #        'dG_solv_aq_298 [kcal/mol]', 'stdev_dG_solv_aq_298 [kcal/mol]',
# #        'logS_aq_298 [log10(mol/L)]', 'stdev_logS_aq_298 [log10(mol/L)]',
# #        'logS_298_from_aq [log10(mol/L)]',
# #        'stdev_logS_298_from_aq [log10(mol/L)]', 'logK_298 [log10(-)]',
# #        'stdev_logK_298 [log10(-)]', 'logK_aq_298 [log10(-)]',
# #        'stdev_logK_aq_298 [log10(-)]', 'error', 'mols', 'mw', 'solubility',
# #        'solubility_mass', 'conservative_solubility',
# #        'conservative_solubility_mass'],
# #       dtype='object')

# # Function to process the dataset
# def create_solute_solvent_combinations(appdata_df):
#     # Get unique datasets
#     datasets = appdata_df['dataset'].unique()
    
#     # Iterate through each dataset
#     for dataset in datasets:
#         # Filter the dataframe for the current dataset
#         df_filtered = appdata_df[appdata_df['dataset'] == dataset]
        
#         # Get unique combinations of 'input_solute' and 'input_solvent'
#         combinations = df_filtered[['input_solute', 'input_solvent']].drop_duplicates()
        
#         # Merge with the required columns to get solubility and other values
#         merged_df = pd.merge(combinations, df_filtered[['input_solute', 'input_solvent', 'logS_aq_298 [log10(mol/L)]', 'logS_298_from_aq [log10(mol/L)]',
#                                                        'logK_298 [log10(-)]', 'logK_aq_298 [log10(-)]', 'solvent_name', 'solubility', 'conservative_solubility', ]], 
#                              on=['input_solute', 'input_solvent'], how='left')
        
#         # Drop duplicates in case of redundant rows
#         merged_df = merged_df.drop_duplicates()
        
#         # Save the result to a CSV file named after the dataset
#         merged_df.to_csv(f'data/appdata/solute_solvent_combinations/{dataset}_solute_solvent_combinations.csv', index=False)

# # Assuming appdata_df is your DataFrame
# create_solute_solvent_combinations(appdata_df)

# appdata_df['solute_smiles'] = appdata_df['full_smiles'].str.replace(r'\.[^\.]*$', '', regex=True)
# appdata_df = appdata_df.drop_duplicates()

# solvents = appdata_df['solvent_name'].unique().tolist()
# membranes = appdata_df['membrane'].unique().tolist()

# print(len(appdata_df))
# print(len(appdata_df['solute_smiles'].unique()))


# #Get all unique smiles and save in new csv file

# for dset in ["catalyst", "coconut", "fda", "genotoxic", "pigs", "pollutants", "ppps", "surfs"]:
#     df = pd.read_csv(f'data/appdata/solute_solvent_combinations/{dset}_solute_solvent_combinations.csv')
#     unique_solute_smiles = df['input_solute'].unique().tolist()
#     mol_df = pd.DataFrame({'solute_smiles': unique_solute_smiles})
#     if dset == "genotoxic":
#         mol_df = mol_df[~mol_df['solute_smiles'].isin(["O", "CNC"])]
#     mol_df.to_csv(f'data/appdata/all_unique/all_unique_solute_smiles_{dset}.csv', index=False)


from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def standardize_smiles(smiles):
    """Standardize a SMILES string and return canonical SMILES."""
    if pd.isna(smiles) or not str(smiles).strip():
        return None

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None

    # Apply chemical standardization
    mol = rdMolStandardize.Cleanup(mol)

    # Normalize tautomers so equivalent tautomeric forms are merged
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)

    # Generate canonical SMILES
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


# Read the SMILES columns from both datasets
df1 = pd.read_csv("data/appdata/all_unique/all_unique_solute_smiles_genotoxic.csv")
df2 = pd.read_csv("data/appdata/external_data/ames_dataset.csv")
df2 = df2[df2["Y"] == 1]  # Filter for positive Ames test results

smiles1 = df1["solute_smiles"]
smiles2 = df2["SMILES"]

# Combine the two sets
combined = pd.concat([smiles1, smiles2], ignore_index=True)

# Standardize and canonicalize each SMILES
standardized = combined.apply(standardize_smiles)

# Count invalid or missing SMILES
invalid_count = standardized.isna().sum()

# Remove invalid entries and chemically equivalent duplicates
unique_smiles = standardized.dropna().drop_duplicates()

# Save as a single-column CSV
output = pd.DataFrame({"solute_smiles": unique_smiles})
output.to_csv("data/appdata/all_unique/all_unique_solute_smiles_exgenotoxic.csv", index=False)

print(f"Input SMILES: {len(combined)}")
print(f"Invalid or missing SMILES: {invalid_count}")
print(f"Unique standardized molecules: {len(unique_smiles)}")
print("Saved to data/appdata/all_unique/all_unique_solute_smiles_exgenotoxic.csv")
