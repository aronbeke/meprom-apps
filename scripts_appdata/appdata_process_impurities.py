import pandas as pd
import numpy as np
from rdkit import Chem
from tqdm import tqdm

tqdm.pandas()  # show progress bar

### USPTO

# === Load data ===
raw_df = pd.read_csv('data/appdata/impurities/uspto_p_uspto_i_pairs_raw.csv')  # has product_smiles
uspto_p_unique_df = pd.read_csv('data/appdata/samples/unique_solutes/uspto_p_unique_solutes.csv')  # has input_solute
len_old = len(uspto_p_unique_df)

# === Canonicalize SMILES ===
def canonicalize(smi):
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return np.nan
        return Chem.MolToSmiles(mol, canonical=True)
    except:
        return np.nan

raw_df['product_smiles_canon'] = raw_df['product_smiles'].progress_apply(canonicalize)
uspto_p_unique_df['input_smiles_canon'] = uspto_p_unique_df['input_solute'].progress_apply(canonicalize)

# === Create a mapping from canonical form to representative input_smiles ===
canon_to_input = dict(zip(uspto_p_unique_df['input_smiles_canon'], uspto_p_unique_df['input_solute']))

# === Match each product to its alternative input_smiles ===
raw_df['product_smiles_alt'] = raw_df['product_smiles_canon'].map(canon_to_input)

# === For unmatched cases, use the original product_smiles ===
raw_df['product_smiles_alt'] = raw_df.apply(
    lambda row: row['product_smiles'] if pd.isna(row['product_smiles_alt']) else row['product_smiles_alt'],
    axis=1
)

# # === Add missing smiles to the unique solute list ===
# uspto_p_unique_df = uspto_p_unique_df.drop(columns=['input_smiles_canon'])

# new_smiles = set(raw_df[raw_df['product_smiles_alt'] == raw_df['product_smiles']]['product_smiles'].tolist())
# new_entries_df = pd.DataFrame({
#     'input_solute': list(new_smiles)
# })

# # Append and remove duplicates (by canonical form)
# uspto_p_unique_df = pd.concat([uspto_p_unique_df, new_entries_df], ignore_index=True)
# uspto_p_unique_df = uspto_p_unique_df.drop_duplicates()
# len_new = len(uspto_p_unique_df)

# # === Report ===
# print(f"New unique solutes added: {len_new-len_old}")

# === Save updated files ===
raw_df.to_csv('data/appdata/impurities/uspto_p_uspto_i_pairs.csv', index=False)
# uspto_p_unique_df.to_csv('data/appdata/samples/unique_solutes/uspto_p_unique_solutes.csv', index=False)



# ### FDA
# # === Load data ===
# raw_df = pd.read_csv('data/appdata/impurities/fda_fda_i_pairs.csv')  # has product_smiles
# fda_unique_df = pd.read_csv('data/appdata/samples/unique_solutes/fda_unique_solutes.csv')  # has input_solute
# len_old = len(fda_unique_df)

# new_smiles = set(raw_df['product_smiles'].tolist()) - set(fda_unique_df['input_solute'].tolist())
# new_entries_df = pd.DataFrame({
#     'input_solute': list(new_smiles)
# })

# # Append and remove duplicates (by canonical form)
# fda_unique_df = pd.concat([fda_unique_df, new_entries_df], ignore_index=True)
# fda_unique_df = fda_unique_df.drop_duplicates()
# len_new = len(fda_unique_df)

# # === Report ===
# print(f"New FDA unique solutes added: {len_new-len_old}")

# # === Save updated files ===
# fda_unique_df.to_csv('data/appdata/samples/unique_solutes/fda_unique_solutes.csv', index=False)