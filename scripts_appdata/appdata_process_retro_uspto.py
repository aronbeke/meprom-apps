### ---- RETRO PROCESSING ---- ###
# Retrosynthesis-based precursor-product pair generation
# This code helps generate precursors for smiles from a dataset (FDA) to generate separation scenarios. Reaction templates are from datamol

from rdchiral.main import rdchiralRunText
reaction_smarts = '[C:1][OH:2]>>[C:1][O:2][C]'
reactant_smiles = 'OCC(=O)OCCCO'
outcomes = rdchiralRunText(reaction_smarts, reactant_smiles)
print(outcomes)

import json
def load_reactions(json_file):
    with open(json_file, 'r') as f:
        reactions = json.load(f)
    return reactions

reactions = load_reactions('data/appdata/retro/reactions.json')

from rdkit import Chem
import rdchiral.main as rdc
import pandas as pd

# reaction_templates = {
#     'Ester formation': '[C:1](=O)O[C:2]>>[C:1](=O)O.[C:2]O',
#     'Amide formation': '[C:1](=O)N[C:2]>>[C:1](=O)OH.[C:2]NH2',
#     'Suzuki coupling': '[c:1][c:2][B:3](O)O>>[c:1][Br].[c:2][B:3](O)O',
# }
reaction_templates = {name: data['retro_smarts'] for name, data in reactions.items()}

# Your list of product SMILES (e.g., from a CSV)
df = pd.read_csv('data/appdata/solute_solvent_combinations/fda_solute_solvent_combinations.csv')

n_sample = min(3000, len(df))
df = df.sample(n=n_sample, random_state=42) 

product_smiles_list = df['input_solute'].unique().tolist()

results = []

for smi in product_smiles_list:
    for rxn_name, smarts in reaction_templates.items():
        try:
            # Initialize the retrosynthesis reaction
            rxn = rdc.rdchiralReaction(smarts)
            # Prepare the product molecule for retrosynthesis
            reactants_input = rdc.rdchiralReactants(smi)
            # Run the retrosynthesis reaction
            predicted_reactants = rdc.rdchiralRun(rxn, reactants_input)
            for r in predicted_reactants:
                results.append({
                    'product_smiles': smi,
                    'reaction_name': rxn_name,
                    'predicted_reactants': r
                })
        except Exception as e:
            print(f"Error for SMILES {smi} with rule {rxn_name}: {e}")

# Convert results to a DataFrame and save to CSV
df = pd.DataFrame(results)
df.to_csv('data/appdata/retro/retrosynthesis_output.csv', index=False)

# Create a new list for exploded rows
exploded_rows = []

for _, row in df.iterrows():
    reactants_str = row['predicted_reactants']
    # Split by '.' to separate individual reactants
    individual_reactants = reactants_str.split('.')
    for reactant in individual_reactants:
        exploded_rows.append({
            'product_smiles': row['product_smiles'],
            'reaction_name': row['reaction_name'],
            'reactant': reactant
        })

# Create new DataFrame with one reactant per row
exploded_df = pd.DataFrame(exploded_rows)

# Optional: save to new CSV
exploded_df.to_csv('data/appdata/retro/retrosynthesis_exploded_reactants.csv', index=False)

# Load the CSV
df = pd.read_csv("data/appdata/retro/retrosynthesis_output.csv")

# Shuffle the rows
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the shuffled data
df_shuffled.to_csv("data/appdata/retro/shuffled_retrosynthesis_output.csv", index=False)




## ---- USPTO ---- ###


import pandas as pd
df1 = pd.read_csv('data/appdata/uspto50k/raw_train.csv')
df2 = pd.read_csv('data/appdata/uspto50k/raw_val.csv')
df3 = pd.read_csv('data/appdata/uspto50k/raw_test.csv')
df_combined = pd.concat([df1, df2, df3], ignore_index=True)
df_combined.to_csv('data/appdata/uspto50k/raw_combined.csv', index=False)

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdChemReactions

# Load your DataFrame
df = pd.read_csv("data/appdata/uspto50k/raw_combined.csv")
reaction_col = "reactants>reagents>production"

def canonicalize(smiles):
    """Canonicalize SMILES and remove atom mapping."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    # Remove atom mapping
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)

def split_reaction(rxn):
    """Split reaction into reactant, reagent, product and canonicalize each."""
    if ">" not in rxn:
        return pd.Series([None, None, None], index=["reactant_smiles", "reagent_smiles", "product_smiles"])

    parts = rxn.split(">")
    if len(parts) == 3:
        reactant, reagent, product = parts
    elif len(parts) == 2:
        left, product = parts
        reactant = left
        reagent = ""
    else:
        return pd.Series([None, None, None], index=["reactant_smiles", "reagent_smiles", "product_smiles"])

    return pd.Series([
        canonicalize(reactant),
        canonicalize(reagent) if reagent else "",
        canonicalize(product)
    ], index=["reactant_smiles", "reagent_smiles", "product_smiles"])

# Apply split and canonicalization
df[['reactant_smiles', 'reagent_smiles', 'product_smiles']] = df[reaction_col].apply(split_reaction)
df = df.drop(columns=[reaction_col])

# Save the DataFrame with new columns
df.to_csv("data/appdata/uspto50k/canonical_combined.csv", index=False)  # replace with your actual file

# Build a new DataFrame of reactant-product pairs
pairs = []

for _, row in df.iterrows():
    product = row['product_smiles']
    if not product:
        continue  # skip invalid rows

    # Process individual reactants
    reactants = row['reactant_smiles'].split('.') if row['reactant_smiles'] else []
    for reactant in reactants:
        reactant = reactant.strip()
        if reactant:
            pairs.append({
                "reactant_smiles": reactant,
                "product_smiles": product
            })

    # Process individual reagents
    reagents = row['reagent_smiles'].split('.') if row['reagent_smiles'] else []
    for reagent in reagents:
        reagent = reagent.strip()
        if reagent:
            pairs.append({
                "reactant_smiles": reagent,
                "product_smiles": product
            })

# Create and save the new DataFrame
pairs_df = pd.DataFrame(pairs)

# def standardize_smiles(smiles):
#     """Standardize SMILES: remove atom mapping and return canonical SMILES."""
#     mol = Chem.MolFromSmiles(smiles)
#     if mol is None:
#         print('problem')
#         return None
#     for atom in mol.GetAtoms():
#         atom.SetAtomMapNum(0)
#     return Chem.MolToSmiles(mol, canonical=True)

# pairs_df['standardized_product_smiles'] = pairs_df['product_smiles'].apply(standardize_smiles)

pairs_df.to_csv("data/appdata/uspto50k/reactant_product_pairs.csv", index=False)


df = pd.read_csv("data/appdata/uspto50k/canonical_combined.csv")

# Shuffle the rows
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the shuffled data
df_shuffled.to_csv("data/appdata/uspto50k/shuffled_canonical_combined.csv", index=False)


# # Find original smiles

# solute_df = pd.read_csv("data/appdata/solute_solvent_combinations/uspto_p_solute_solvent_combinations.csv")

# def find_original_input_smiles(std_prod):
#     return standardized_to_original.get(std_prod, "")

# solute_df['standardized_input_solute'] = solute_df['input_solute'].apply(standardize_smiles)
# standardized_to_original = dict(zip(solute_df['standardized_input_solute'], solute_df['input_solute']))

# pairs_df['original_product_input_smiles'] = pairs_df['standardized_product_smiles'].apply(find_original_input_smiles)

# pairs_df = pairs_df.drop(columns=['standardized_product_smiles'])
# full_pairs_df = pairs_df[(pairs_df['original_product_input_smiles'] != "")]
# pairs_df.to_csv("data/appdata/uspto50k/reactant_product_pairs_with_original_input_complete.csv", index=False)
# full_pairs_df.to_csv("data/appdata/uspto50k/reactant_product_pairs_with_original_input.csv", index=False)