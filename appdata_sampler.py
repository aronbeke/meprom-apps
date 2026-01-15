import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.DataStructs.cDataStructs import ExplicitBitVect
from rdkit.Chem import PandasTools, AllChem, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
import re



class MorganFP:
    def __init__(self, fp, names):
        self.fp = fp
        self.names = names

    def __str__(self):
        return f"MorganFP ({len(self.fp)} bits, dtype={self.fp.dtype})"

    def __len__(self):
        return len(self.fp)

def get_cfps(mol, radius=2, nBits=1024, counts=False, dtype=None):
    '''Get the Morgan fingerprint of a molecule. Feature utilization not implemented.'''
    if mol is None:
        return None
    if dtype is None:
        dtype = np.float32 if counts else np.uint8
    arr = np.zeros((nBits,), dtype)

    gen = GetMorganGenerator(
        radius=radius,
        countSimulation=counts,
        includeChirality=False,
        useBondTypes=True,
        onlyNonzeroInvariants=False,
        includeRingMembership=True
    )

    #Compute fingerprint (returns an ExplicitBitVect or UIntSparseIntVect)
    fp = gen.GetFingerprint(mol)

    #Convert to numpy array
    DataStructs.ConvertToNumpyArray(fp, arr)

    return MorganFP(arr, range(nBits))


def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))
    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)
    return fp


def clean_smiles(smiles):
    # Remove surrounding quotation marks, then normalize whitespace
    smiles = str(smiles).strip().strip('"').strip()
    # Split on any whitespace (including newlines), then deduplicate
    tokens = re.split(r'\s+', smiles)
    # If all tokens are the same, return just one
    if len(set(tokens)) == 1:
        return tokens[0]
    # Otherwise, return as-is (you may want to log these)
    return smiles


# ### STANDARD STUFF


# folder_path = Path('data/appdata/solute_solvent_combinations')  # replace with your path
# file_list = [str(p) for p in folder_path.glob('*_solute_solvent_combinations.csv')]

# for file_path in file_list:
#     df = pd.read_csv(file_path)
    
#     if 'input_solute' in df.columns:
#         df['input_solute'] = df['input_solute'].apply(clean_smiles)
#         df.to_csv(file_path, index=False)
#     else:
#         print(f"Warning: 'input_solute' column not found")

# for file in file_list:
#     df = pd.read_csv(file)
#     solutes = df['input_solute'].unique()
#     no_solutes = len(solutes)

#     no_samples = min(1000, no_solutes)
#     print(f'File: {file}')
#     print(f'Number of samples: {no_samples}')

#     # Randomly sample solutes and create a new DataFrame with records containing only the sampled solutes
#     sampled_solutes = np.random.choice(solutes, no_samples, replace=False)
#     sampled_df = df[df['input_solute'].isin(sampled_solutes)]
#     sampled_df = sampled_df.reset_index(drop=True)

#     # Save the sampled DataFrame to a new CSV file
#     output_file = file.replace('.csv', '_sampled.csv')
#     sampled_df.to_csv(output_file, index=False)

# folder_path = Path('data/appdata/solute_solvent_combinations')  # replace with your path

# datasets = ['fda', 'surfs', 'pollutants', 'pigs', 'coconut', 'genotoxic', 'ppps', 'catalyst']

# # For each dataset, read the sampled CSV file and extract the unique solutes. Generate 1024-bit Morgan fingerprints for each solute and save them to a new CSV file.

# fp_dict = {}

# for dataset in datasets:
#     sampled_file = folder_path / f'{dataset}_solute_solvent_combinations_sampled.csv'
#     df = pd.read_csv(sampled_file)
#     solutes = df['input_solute'].unique()
#     no_solutes = len(solutes)

#     print(f'Dataset: {dataset}')
#     print(f'Number of solutes: {no_solutes}')

#     # Start a new DataFrame with 'solutes' as column 
#     solutes_morgan_df = pd.DataFrame(solutes, columns=['input_solute'])

#     PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute')
#     solutes_morgan_df['FP'] = solutes_morgan_df['ROMol'].map(get_cfps)

#     fp_dict[dataset] = solutes_morgan_df

# folder_path = Path('data/appdata/samples')  # replace with your path
# dataset_pairs = [ ('fda','genotoxic'), ('fda', 'catalyst'),
#                  ('coconut','pollutants'), ('coconut','surfs'), ('coconut','ppps'), ('pigs','pollutants'), ('pigs','surfs'), ('pigs','ppps')]

# for dataset1, dataset2 in dataset_pairs:
#     print(f'Comparing {dataset1} and {dataset2}')

#     df1 = fp_dict[dataset1]
#     df2 = fp_dict[dataset2]

#     # List to collect similarity rows
#     similarity_rows = []

#     for i, row1 in df1.iterrows():
#         for j, row2 in df2.iterrows():
#             fp1 = row1['FP']
#             fp2 = row2['FP']

#             fp1_rdkit = np_to_rdkit_fp(fp1.fp)
#             fp2_rdkit = np_to_rdkit_fp(fp2.fp)

#             if fp1_rdkit is None or fp2_rdkit is None:
#                 continue  # Skip this pair
#             similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

#             # Store result
#             similarity_rows.append({
#                 f'input_solute_{dataset1}': row1['input_solute'],
#                 f'input_solute_{dataset2}': row2['input_solute'],
#                 'similarity': similarity
#             })

#     # Convert to DataFrame
#     similarity_df = pd.DataFrame(similarity_rows)

#     # Save to CSV
#     output_file = folder_path / f'{dataset1}_{dataset2}_sampled_similarity.csv'
#     similarity_df.to_csv(output_file, index=False)







# ### --- SPECIAL HANDLING FDA-RETRO --- ###

# folder_path = Path('data/appdata/samples')

# def np_to_rdkit_fp(np_arr):
#     fp = ExplicitBitVect(len(np_arr))
#     for i, bit in enumerate(np_arr):
#         if bit:
#             fp.SetBit(i)
#     return fp

# sampled_file = 'data/appdata/retro/retrosynthesis_exploded_reactants.csv'
# df = pd.read_csv(sampled_file)

# solutes_morgan_df = df[['product_smiles', 'reactant']].drop_duplicates().reset_index(drop=True)
# solutes_morgan_df.columns = ['input_solute_fda', 'input_solute_retro']

# PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_fda', molCol='input_solute_fda_mol')
# PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_retro', molCol='input_solute_retro_mol')
# solutes_morgan_df['FP_fda'] = solutes_morgan_df['input_solute_fda_mol'].map(get_cfps)
# solutes_morgan_df['FP_retro'] = solutes_morgan_df['input_solute_retro_mol'].map(get_cfps)

# # Randomly sample up to 1000 rows
# n_sample = min(3000, len(solutes_morgan_df))
# solutes_morgan_df = solutes_morgan_df.sample(n=n_sample, random_state=42)  # Set seed for reproducibility

# # List to collect similarity rows
# similarity_rows = []

# for i, row1 in solutes_morgan_df.iterrows():
#     fp1 = row1['FP_fda']
#     fp2 = row1['FP_retro']

#     fp1_rdkit = np_to_rdkit_fp(fp1.fp)
#     fp2_rdkit = np_to_rdkit_fp(fp2.fp)
#     similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

#     # Store result
#     similarity_rows.append({
#         f'input_solute_fda': row1['input_solute_fda'],
#         f'input_solute_retro': row1['input_solute_retro'],
#         'similarity': similarity
#     })

# # Convert to DataFrame
# similarity_df = pd.DataFrame(similarity_rows)

# # Save to CSV
# output_file = folder_path / f'fda_retro_sampled_similarity.csv'
# similarity_df.to_csv(output_file, index=False)







# ### --- SPECIAL HANDLING USPTO --- ###

# datasets = ['genotoxic', 'catalyst']
# folder_path = Path('data/appdata/solute_solvent_combinations')  # replace with your path
# fp_dict = {}

# for dataset in datasets:
#     sampled_file = folder_path / f'{dataset}_solute_solvent_combinations_sampled.csv'
#     df = pd.read_csv(sampled_file)
#     solutes = df['input_solute'].unique()
#     no_solutes = len(solutes)

#     print(f'Dataset: {dataset}')
#     print(f'Number of solutes: {no_solutes}')

#     # Start a new DataFrame with 'solutes' as column 
#     solutes_morgan_df = pd.DataFrame(solutes, columns=['input_solute'])

#     PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute')
#     solutes_morgan_df['FP'] = solutes_morgan_df['ROMol'].map(get_cfps)

#     fp_dict[dataset] = solutes_morgan_df


# folder_path = Path('data/appdata/samples')

# def np_to_rdkit_fp(np_arr):
#     fp = ExplicitBitVect(len(np_arr))
#     for i, bit in enumerate(np_arr):
#         if bit:
#             fp.SetBit(i)
#     return fp

# sampled_file = 'data/appdata/uspto50k/reactant_product_pairs.csv'
# df = pd.read_csv(sampled_file)

# solutes_morgan_df = df[['product_smiles', 'reactant_smiles']].drop_duplicates().reset_index(drop=True)
# solutes_morgan_df.columns = ['input_solute_uspto50k_p', 'input_solute_uspto50k_r']

# PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_uspto50k_p', molCol='input_solute_uspto50k_p_mol')
# PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_uspto50k_r', molCol='input_solute_uspto50k_r_mol')
# solutes_morgan_df['FP_uspto50k_p'] = solutes_morgan_df['input_solute_uspto50k_p_mol'].map(get_cfps)
# solutes_morgan_df['FP_uspto50k_r'] = solutes_morgan_df['input_solute_uspto50k_r_mol'].map(get_cfps)

# # Randomly sample up to 1000 rows
# n_sample1 = min(3000, len(solutes_morgan_df))
# n_sample2 = min(1000, len(solutes_morgan_df))
# solutes_morgan_df1 = solutes_morgan_df.sample(n=n_sample1, random_state=42)  # Set seed for reproducibility
# solutes_morgan_df2 = solutes_morgan_df.sample(n=n_sample2, random_state=24)  # Set seed for reproducibility

# # List to collect similarity rows
# similarity_rows = []

# for i, row1 in solutes_morgan_df1.iterrows():
#     fp1 = row1['FP_uspto50k_p']
#     fp2 = row1['FP_uspto50k_r']

#     fp1_rdkit = np_to_rdkit_fp(fp1.fp)
#     fp2_rdkit = np_to_rdkit_fp(fp2.fp)
#     similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

#     # Store result
#     similarity_rows.append({
#         f'input_solute_uspto_p': row1['input_solute_uspto50k_p'],
#         f'input_solute_uspto_r': row1['input_solute_uspto50k_r'],
#         'similarity': similarity
#     })

# # Convert to DataFrame
# similarity_df = pd.DataFrame(similarity_rows)
# output_file = folder_path / 'uspto_p_uspto_r_sampled_similarity.csv'
# similarity_df.to_csv(output_file, index=False)

# ###

# combos_to_create = [('uspto_p','genotoxic'), ('uspto_p','catalyst')]

# for dataset1, dataset2 in combos_to_create:

#     df1 = solutes_morgan_df2.copy()
#     df2 = fp_dict[dataset2]

#     # List to collect similarity rows
#     similarity_rows = []

#     for i, row1 in df1.iterrows():
#         for j, row2 in df2.iterrows():
#             fp1 = row1['FP_uspto50k_p']
#             fp2 = row2['FP']

#             fp1_rdkit = np_to_rdkit_fp(fp1.fp)
#             fp2_rdkit = np_to_rdkit_fp(fp2.fp)

#             if fp1_rdkit is None or fp2_rdkit is None:
#                 continue  # Skip this pair
#             similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

#             # Store result
#             similarity_rows.append({
#                 f'input_solute_{dataset1}': row1['input_solute_uspto50k_p'],
#                 f'input_solute_{dataset2}': row2['input_solute'],
#                 'similarity': similarity
#             })

#     # Convert to DataFrame
#     similarity_df = pd.DataFrame(similarity_rows)

#     # Save to CSV
#     output_file = folder_path / f'{dataset1}_{dataset2}_sampled_similarity.csv'
#     similarity_df.to_csv(output_file, index=False)



### --- SPECIAL HANDLING IMPURITIES --- ###

folder_path = Path('data/appdata/samples/pairs_from_combinations')

def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))
    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)
    return fp

sampled_file = 'data/appdata/fda_impurities/fda_fda_i_pairs.csv'
df = pd.read_csv(sampled_file)

solutes_morgan_df = df[['product_smiles', 'impurity_smiles']].drop_duplicates().reset_index(drop=True)
solutes_morgan_df.columns = ['input_solute_fda', 'input_solute_fda_i']

PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_fda', molCol='input_solute_fda_mol')
PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_fda_i', molCol='input_solute_fda_i_mol')
solutes_morgan_df['FP_fda'] = solutes_morgan_df['input_solute_fda_mol'].map(get_cfps)
solutes_morgan_df['FP_fda_i'] = solutes_morgan_df['input_solute_fda_i_mol'].map(get_cfps)

# Randomly sample up to 1000 rows
n_sample = min(3000, len(solutes_morgan_df))
solutes_morgan_df = solutes_morgan_df.sample(n=n_sample, random_state=42)  # Set seed for reproducibility

# List to collect similarity rows
similarity_rows = []

for i, row1 in solutes_morgan_df.iterrows():
    fp1 = row1['FP_fda']
    fp2 = row1['FP_fda_i']

    fp1_rdkit = np_to_rdkit_fp(fp1.fp)
    fp2_rdkit = np_to_rdkit_fp(fp2.fp)
    similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

    # Store result
    similarity_rows.append({
        f'input_solute_fda': row1['input_solute_fda'],
        f'input_solute_fda_i': row1['input_solute_fda_i'],
        'similarity': similarity
    })

# Convert to DataFrame
similarity_df = pd.DataFrame(similarity_rows)

# Save to CSV
output_file = folder_path / f'fda_fda_i_sampled_similarity.csv'
similarity_df.to_csv(output_file, index=False)

###

folder_path = Path('data/appdata/samples/pairs_from_combinations')

def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))
    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)
    return fp

sampled_file = 'data/appdata/uspto_impurities/uspto_p_uspto_i_pairs.csv'
df = pd.read_csv(sampled_file)

solutes_morgan_df = df[['product_smiles_alt', 'impurity_smiles']].drop_duplicates().reset_index(drop=True)
solutes_morgan_df.columns = ['input_solute_uspto_p', 'input_solute_uspto_i']

PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_uspto_p', molCol='input_solute_uspto_p_mol')
PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol='input_solute_uspto_i', molCol='input_solute_uspto_i_mol')
solutes_morgan_df['FP_uspto_p'] = solutes_morgan_df['input_solute_uspto_p_mol'].map(get_cfps)
solutes_morgan_df['FP_uspto_i'] = solutes_morgan_df['input_solute_uspto_i_mol'].map(get_cfps)

# Randomly sample up to 1000 rows
n_sample = min(3000, len(solutes_morgan_df))
solutes_morgan_df = solutes_morgan_df.sample(n=n_sample, random_state=42)  # Set seed for reproducibility

# List to collect similarity rows
similarity_rows = []

for i, row1 in solutes_morgan_df.iterrows():
    fp1 = row1['FP_uspto_p']
    fp2 = row1['FP_uspto_i']

    fp1_rdkit = np_to_rdkit_fp(fp1.fp)
    fp2_rdkit = np_to_rdkit_fp(fp2.fp)
    similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

    # Store result
    similarity_rows.append({
        f'input_solute_uspto_p': row1['input_solute_uspto_p'],
        f'input_solute_uspto_i': row1['input_solute_uspto_i'],
        'similarity': similarity
    })

# Convert to DataFrame
similarity_df = pd.DataFrame(similarity_rows)

# Save to CSV
output_file = folder_path / f'uspto_p_uspto_i_sampled_similarity.csv'
similarity_df.to_csv(output_file, index=False)




### --- GET PERCENTILES --- ###

from glob import glob

similarity_folder = Path('data/appdata/samples/pairs_from_combinations')
similarity_files = glob(str(similarity_folder / '*_sampled_similarity.csv'))

threshold_data = []

for file in similarity_files:
    df = pd.read_csv(file)

    low_thresh = df['similarity'].quantile(0.33)
    high_thresh = df['similarity'].quantile(0.66)

    # Get combination name from file
    filename = Path(file).stem  # e.g., "fda_genotoxic_sampled_similarity"
    combination = filename.replace('_sampled_similarity', '')

    threshold_data.append({
        'combination': combination,
        'low_threshold': low_thresh,
        'high_threshold': high_thresh
    })

# Create summary DataFrame and save
threshold_df = pd.DataFrame(threshold_data)
output_summary_file = similarity_folder / 'similarity_thresholds_33_66.csv'
threshold_df.to_csv(output_summary_file, index=False)

print(f"Saved similarity thresholds to {output_summary_file}")






### --- SEPARATE SAMPLING FOR TEA --- ###

# Paths
similarity_folder = Path('data/appdata/samples/pairs_from_combinations')
threshold_file = similarity_folder / 'similarity_thresholds_33_66.csv'
output_folder = Path('data/appdata/samples/sampled_pairs_by_similarity')
output_folder.mkdir(parents=True, exist_ok=True)

# Load thresholds
threshold_df = pd.read_csv(threshold_file)
thresholds = dict()
for _, row in threshold_df.iterrows():
    thresholds[row['combination']] = {
        'low': row['low_threshold'],
        'high': row['high_threshold']
    }

# Get all similarity files
similarity_files = glob(str(similarity_folder / '*_sampled_similarity.csv')) ### !!!

for file in similarity_files:
    filename = Path(file).stem
    combination = filename.replace('_sampled_similarity', '')

    print(f"Processing: {combination}")

    df = pd.read_csv(file)

    # Get thresholds
    low_thresh = thresholds[combination]['low']
    high_thresh = thresholds[combination]['high']

    # Split into similarity groups
    low_df = df[df['similarity'] <= low_thresh].copy()
    average_df = df[(df['similarity'] > low_thresh) & (df['similarity'] <= high_thresh)].copy()
    high_df = df[df['similarity'] > high_thresh].copy()

    def save_sampled(df_subset, label):
        if df_subset.empty:
            print(f"No data for {combination} - {label}")
            return
        sampled = df_subset.sample(n=min(len(df_subset), 1000), random_state=42).reset_index(drop=True)
        output_path = output_folder / f'{combination}_{label}_similarity_samples.csv'
        sampled.to_csv(output_path, index=False)

    save_sampled(low_df, 'low')
    save_sampled(average_df, 'average')
    save_sampled(high_df, 'high')


# ### Create unique solute list from saved CSVs ###

# # Set folder paths
# similarity_folder = Path('data/appdata/samples')
# unique_folder = similarity_folder / 'unique_solutes'
# unique_folder.mkdir(exist_ok=True)

# # Find all similarity CSV files in the folder
# similarity_files = glob(str(similarity_folder / '*_sampled_similarity.csv'))

# # Datasets to process
# datasets = ['fda', 'surfs', 'pollutants', 'pigs', 'coconut',
#             'genotoxic', 'ppps', 'catalyst', 'uspto_p', 'uspto_r', 'retro']

# # Loop through each dataset
# for dset in datasets:
#     unique_solutes = set()

#     # Loop through all relevant files containing this dataset name
#     for file in similarity_files:
#         if dset in Path(file).stem:
#             df = pd.read_csv(file)

#             # Look for columns like 'input_solute_fda', 'input_solute_catalyst', etc.
#             column_name = f'input_solute_{dset}'
#             if column_name in df.columns:
#                 unique_solutes.update(df[column_name].dropna().unique())

#     # Save unique solutes to CSV if any were found
#     if unique_solutes:
#         out_path = unique_folder / f'{dset}_unique_solutes.csv'
#         pd.Series(sorted(unique_solutes), name='input_solute').to_csv(out_path, index=False)
    
# print("All similarity group samples saved.")