'''
Full sampler for every application case.

NOTE: to re-sample the genotoxic cases alone -- e.g. after re-running
appdata_match_genotoxic.py -- use appdata_sampler_genotoxic.py instead.
This script shares one rng stream across all datasets and selects with
positional df.sample(), so re-running it rewrites every sample file and
needlessly inflates the set of molecules needing fresh predictions.
'''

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


### STANDARD STUFF

folder_path = Path('data/appdata/all_unique')
file_prefix = "all_unique_solute_smiles_"
output_folder = Path('data/appdata/samples')
output_folder.mkdir(parents=True, exist_ok=True)

dataset_pairs = [
    ('coconut', 'pollutants'),
    ('coconut', 'surfs'),
    ('coconut', 'ppps'),
    ('pigs', 'pollutants'),
    ('pigs', 'surfs'),
    ('pigs', 'ppps')
]

file_prefix = "all_unique_solute_smiles_"
n_samples = 3000
random_state = 42

rng = np.random.default_rng(random_state)


def load_smiles(dataset):
    """Load unique solute SMILES from a dataset."""
    file_path = folder_path / f'{file_prefix}{dataset}.csv'
    df = pd.read_csv(file_path)

    # Assuming the SMILES column is named 'solute_smiles'
    smiles = df['solute_smiles'].dropna().unique()

    if dataset == 'coconut':
        smiles_array = pd.Series(smiles).sample(frac=0.1, random_state=42)
        smiles = pd.array(smiles_array.values, dtype='string')

    return smiles


def get_fingerprints(smiles):
    """Generate Morgan fingerprints for a list of SMILES."""
    df = pd.DataFrame(smiles, columns=['input_solute'])

    PandasTools.AddMoleculeColumnToFrame(
        df,
        smilesCol='input_solute'
    )

    df['FP'] = df['ROMol'].map(get_cfps)

    return df


# Cache fingerprints to avoid recalculating them
fp_cache = {}

for dataset1, dataset2 in dataset_pairs:

    print(f'\nComparing {dataset1} and {dataset2}')

    # Load unique SMILES
    if dataset1 not in fp_cache:
        fp_cache[dataset1] = load_smiles(dataset1)

    if dataset2 not in fp_cache:
        fp_cache[dataset2] = load_smiles(dataset2)

    smiles1 = fp_cache[dataset1]
    smiles2 = fp_cache[dataset2]

    print(f'Number of products: {len(smiles1)}')
    print(f'Number of impurities: {len(smiles2)}')

    # Calculate the maximum number of unique combinations
    total_combinations = len(smiles1) * len(smiles2)
    actual_samples = min(n_samples, total_combinations)

    # Randomly sample unique product-impurity pairs
    sampled_indices = rng.choice(
        total_combinations,
        size=actual_samples,
        replace=False
    )

    # Convert sampled indices into product and impurity indices
    product_indices = sampled_indices // len(smiles2)
    impurity_indices = sampled_indices % len(smiles2)

    sampled_products = smiles1[product_indices]
    sampled_impurities = smiles2[impurity_indices]

    # Generate fingerprints for sampled SMILES
    unique_smiles = pd.unique(
        np.concatenate([sampled_products, sampled_impurities])
    )

    fp_df = get_fingerprints(unique_smiles)

    # Create a lookup dictionary for fingerprints
    fp_lookup = dict(zip(fp_df['input_solute'], fp_df['FP']))

    # Calculate Tanimoto similarity
    similarity_rows = []

    for product, impurity in zip(sampled_products, sampled_impurities):

        fp1 = fp_lookup[product]
        fp2 = fp_lookup[impurity]

        if fp1 is None or fp2 is None:
            continue

        fp1_rdkit = np_to_rdkit_fp(fp1.fp)
        fp2_rdkit = np_to_rdkit_fp(fp2.fp)

        if fp1_rdkit is None or fp2_rdkit is None:
            continue

        similarity = DataStructs.TanimotoSimilarity(
            fp1_rdkit,
            fp2_rdkit
        )

        similarity_rows.append({
            f'input_solute_{dataset1}': product,
            f'input_solute_{dataset2}': impurity,
            'similarity': similarity
        })

    # Save results
    similarity_df = pd.DataFrame(similarity_rows)

    output_file = (
        output_folder /
        f'{dataset1}_{dataset2}_samples.csv'
    )

    similarity_df.to_csv(output_file, index=False)

    print(f'Saved {len(similarity_df)} pairs to {output_file}')




### --- SPECIAL HANDLING CATALYST AND GENOTOX --- ###

from pathlib import Path
import pandas as pd
import numpy as np

from rdkit import Chem, DataStructs
from rdkit.DataStructs.cDataStructs import ExplicitBitVect
from rdkit.Chem import PandasTools


# ============================================================
# SPECIAL APPLICATION CASES
# ============================================================

# File, product column, impurity column,
# primary label, secondary label, dataset1, dataset2

specials = [
    (
        "data/appdata/matching_catalyst/fda_catalyst_samples_complete.csv",
        "product_smiles", "catalyst_smiles",
        "catalyst_label_selected", "rxn_label",
        "fda", "catalyst"
    ),
    (
        "data/appdata/matching_catalyst/uspto_p_catalyst_samples_complete.csv",
        "product_smiles", "catalyst_smiles",
        "catalyst_label_selected", "rxn_label",
        "uspto_p", "catalyst"
    ),
    (
        "data/appdata/matching_genotoxic/fda_genotoxic_samples.csv",
        "product_smiles", "impurity_smiles",
        "genotoxicity_class", None,
        "fda", "genotoxic"
    ),
    (
        "data/appdata/matching_genotoxic/uspto_genotoxic_samples.csv",
        "product_smiles", "impurity_smiles",
        "genotoxicity_class", None,
        "uspto_p", "genotoxic"
    ),
]


# ============================================================
# SETTINGS
# ============================================================

folder_path = Path("data/appdata/samples")
folder_path.mkdir(parents=True, exist_ok=True)

n_samples = 3000
random_state = 42

rng = np.random.default_rng(random_state)


# ============================================================
# FINGERPRINT CONVERSION
# ============================================================

def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))

    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)

    return fp


# ============================================================
# BALANCED ALLOCATION
# ============================================================

def allocate_equally(capacities, total, rng):
    """
    Allocate total samples as equally as possible across groups,
    respecting the maximum capacity of each group.

    Any unallocated quota is redistributed to groups with
    remaining capacity.
    """

    allocations = np.zeros(len(capacities), dtype=int)

    total = min(total, sum(capacities))

    remaining = total

    while remaining > 0:

        active = [
            i for i, capacity in enumerate(capacities)
            if allocations[i] < capacity
        ]

        if not active:
            break

        # Randomize order to avoid systematic priority
        # for the first groups when distributing remainders.
        active = rng.permutation(active)

        # Allocate one sample per active group per round.
        for i in active:

            if remaining == 0:
                break

            allocations[i] += 1
            remaining -= 1

    return allocations


# ============================================================
# STRATIFIED SAMPLING
# ============================================================

def stratified_sample(
    df,
    primary_label,
    secondary_label,
    n_samples,
    rng
):
    """
    Hierarchical stratified sampling:

    1. Equal allocation across primary labels.
    2. Equal allocation across secondary labels
       within each primary label, if provided.
    3. Capacity-aware redistribution.
    4. Sampling without replacement at record level.

    All original columns are retained.
    """

    # --------------------------------------------------------
    # Primary stratification
    # --------------------------------------------------------

    primary_groups = list(
        df.groupby(
            primary_label,
            dropna=False,
            sort=False
        )
    )

    primary_capacities = [
        len(group) for _, group in primary_groups
    ]

    primary_allocations = allocate_equally(
        primary_capacities,
        n_samples,
        rng
    )

    sampled_groups = []

    print(f"\nPrimary stratification: {primary_label}")

    # --------------------------------------------------------
    # Secondary stratification within each primary category
    # --------------------------------------------------------

    for (primary_value, primary_df), primary_quota in zip(
        primary_groups,
        primary_allocations
    ):

        if primary_quota == 0:
            continue

        print(
            f"\n  Primary label: {primary_value}"
            f" | Available: {len(primary_df)}"
            f" | Allocated: {primary_quota}"
        )

        # ----------------------------------------------------
        # No secondary stratification
        # ----------------------------------------------------

        if secondary_label is None:

            sampled = primary_df.sample(
                n=primary_quota,
                replace=False,
                random_state=int(rng.integers(0, 2**32 - 1))
            )

            sampled_groups.append(sampled)

            continue

        # ----------------------------------------------------
        # Secondary stratification
        # ----------------------------------------------------

        secondary_groups = list(
            primary_df.groupby(
                secondary_label,
                dropna=False,
                sort=False
            )
        )

        secondary_capacities = [
            len(group) for _, group in secondary_groups
        ]

        secondary_allocations = allocate_equally(
            secondary_capacities,
            primary_quota,
            rng
        )

        for (secondary_value, secondary_df), quota in zip(
            secondary_groups,
            secondary_allocations
        ):

            if quota == 0:
                continue

            sampled = secondary_df.sample(
                n=quota,
                replace=False,
                random_state=int(rng.integers(0, 2**32 - 1))
            )

            sampled_groups.append(sampled)

            print(
                f"    Secondary: {secondary_value}"
                f" | Available: {len(secondary_df)}"
                f" | Sampled: {quota}"
            )

    # --------------------------------------------------------
    # Combine sampled records
    # --------------------------------------------------------

    if not sampled_groups:
        return df.iloc[0:0].copy()

    sampled_df = pd.concat(
        sampled_groups,
        ignore_index=True
    )

    # Shuffle final sample
    sampled_df = sampled_df.sample(
        frac=1,
        random_state=int(rng.integers(0, 2**32 - 1))
    ).reset_index(drop=True)

    return sampled_df


# ============================================================
# MORGAN FINGERPRINTS AND SIMILARITY
# ============================================================

def calculate_similarities(
    df,
    product_col,
    impurity_col
):
    """
    Calculate product-impurity Tanimoto similarities.

    Generates fingerprints only for unique SMILES
    appearing in the sampled records.
    """

    unique_smiles = pd.unique(
        pd.concat(
            [
                df[product_col],
                df[impurity_col]
            ],
            ignore_index=True
        ).dropna()
    )

    fp_df = pd.DataFrame(
        unique_smiles,
        columns=["smiles"]
    )

    PandasTools.AddMoleculeColumnToFrame(
        fp_df,
        smilesCol="smiles",
        molCol="mol"
    )

    fp_df["FP"] = fp_df["mol"].map(get_cfps)

    fp_lookup = dict(
        zip(fp_df["smiles"], fp_df["FP"])
    )

    similarities = []

    for product, impurity in zip(
        df[product_col],
        df[impurity_col]
    ):

        fp1 = fp_lookup.get(product)
        fp2 = fp_lookup.get(impurity)

        if fp1 is None or fp2 is None:
            similarities.append(np.nan)
            continue

        fp1_rdkit = np_to_rdkit_fp(fp1.fp)
        fp2_rdkit = np_to_rdkit_fp(fp2.fp)

        if fp1_rdkit is None or fp2_rdkit is None:
            similarities.append(np.nan)
            continue

        similarity = DataStructs.TanimotoSimilarity(
            fp1_rdkit,
            fp2_rdkit
        )

        similarities.append(similarity)

    return similarities


# ============================================================
# MAIN SAMPLING LOOP
# ============================================================

for (
    sampled_file,
    product_col,
    impurity_col,
    primary_label,
    secondary_label,
    dataset1,
    dataset2
) in specials:

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset1} - {dataset2}")
    print("=" * 65)

    # --------------------------------------------------------
    # Load source data
    # --------------------------------------------------------

    df = pd.read_csv(sampled_file)

    required_columns = [
        product_col,
        impurity_col,
        primary_label
    ]

    if secondary_label is not None:
        required_columns.append(secondary_label)

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {sampled_file}: {missing}"
        )

    print(f"Input records: {len(df):,}")

    # --------------------------------------------------------
    # Stratified sampling
    # --------------------------------------------------------

    sampled_df = stratified_sample(
        df=df,
        primary_label=primary_label,
        secondary_label=secondary_label,
        n_samples=n_samples,
        rng=rng
    )

    print(f"\nTotal sampled records: {len(sampled_df):,}")

    # --------------------------------------------------------
    # Calculate product-impurity similarity
    # --------------------------------------------------------

    sampled_df["similarity"] = calculate_similarities(
        sampled_df,
        product_col,
        impurity_col
    )

    # --------------------------------------------------------
    # Save complete records
    # --------------------------------------------------------

    output_file = (
        folder_path /
        f"{dataset1}_{dataset2}_samples.csv"
    )

    sampled_df[f"input_solute_{dataset1}"] = sampled_df[product_col]
    sampled_df[f"input_solute_{dataset2}"] = sampled_df[impurity_col]

    sampled_df.to_csv(
        output_file,
        index=False
    )

    print(f"Saved: {output_file}")

    print(
        f"Missing similarities: "
        f"{sampled_df['similarity'].isna().sum():,}"
    )

print("\n===================================")
print("SPECIAL SAMPLING COMPLETED")
print("===================================")



### --- FURTHER SPECIAL HANDLINGS --- ###

specials = [
    ('data/appdata/retro/retrosynthesis_exploded_reactants.csv', 'product_smiles', 'reactant', 'fda', 'retro'),
    ('data/appdata/uspto50k/reactant_product_pairs.csv', 'product_smiles', 'reactant_smiles', 'uspto_p', 'uspto_r'),
    ('data/appdata/impurities/fda_fda_i_pairs.csv', 'product_smiles', 'impurity_smiles', 'fda', 'fda_i'),
    ('data/appdata/impurities/uspto_p_uspto_i_pairs.csv', 'product_smiles_alt', 'impurity_smiles', 'uspto_p', 'uspto_i')
]

folder_path = Path('data/appdata/samples')

def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))
    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)
    return fp

for sampled_file, product_col, impurity_col, dataset1, dataset2 in specials:
    df = pd.read_csv(sampled_file)

    solutes_morgan_df = df[[product_col, impurity_col]].drop_duplicates().reset_index(drop=True)
    solutes_morgan_df.columns = [f'input_solute_{dataset1}', f'input_solute_{dataset2}']

    PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol=f'input_solute_{dataset1}', molCol=f'input_solute_{dataset1}_mol')
    PandasTools.AddMoleculeColumnToFrame(solutes_morgan_df, smilesCol=f'input_solute_{dataset2}', molCol=f'input_solute_{dataset2}_mol')
    solutes_morgan_df[f'FP_{dataset1}'] = solutes_morgan_df[f'input_solute_{dataset1}_mol'].map(get_cfps)
    solutes_morgan_df[f'FP_{dataset2}'] = solutes_morgan_df[f'input_solute_{dataset2}_mol'].map(get_cfps)

    # Randomly sample up to n rows
    n_sample = min(3000, len(solutes_morgan_df))
    solutes_morgan_df = solutes_morgan_df.sample(n=n_sample, random_state=42)  # Set seed for reproducibility

    # List to collect similarity rows
    similarity_rows = []

    for i, row1 in solutes_morgan_df.iterrows():
        fp1 = row1[f'FP_{dataset1}']
        fp2 = row1[f'FP_{dataset2}']

        fp1_rdkit = np_to_rdkit_fp(fp1.fp)
        fp2_rdkit = np_to_rdkit_fp(fp2.fp)
        similarity = DataStructs.TanimotoSimilarity(fp1_rdkit, fp2_rdkit)

        # Store result
        similarity_rows.append({
            f'input_solute_{dataset1}': row1[f'input_solute_{dataset1}'],
            f'input_solute_{dataset2}': row1[f'input_solute_{dataset2}'],
            'similarity': similarity
        })

    # Convert to DataFrame
    similarity_df = pd.DataFrame(similarity_rows)

    # Save to CSV
    output_file = folder_path / f'{dataset1}_{dataset2}_samples.csv'
    similarity_df.to_csv(output_file, index=False)


### --- POST-PROCESSING --- ###

from glob import glob

samples_folder = Path('data/appdata/samples')
similarity_files = glob(str(samples_folder / '*_samples.csv'))

threshold_data = []

for file in similarity_files:
    df = pd.read_csv(file)

    low_thresh = df['similarity'].quantile(0.33)
    high_thresh = df['similarity'].quantile(0.66)

    # Get combination name from file
    filename = Path(file).stem  # e.g., "fda_genotoxic_sampled_similarity"
    combination = filename.replace('_samples', '')

    threshold_data.append({
        'combination': combination,
        'low_threshold': low_thresh,
        'high_threshold': high_thresh
    })

# Create summary DataFrame and save
threshold_df = pd.DataFrame(threshold_data)
output_summary_file = samples_folder / 'similarity_thresholds_33_66.csv'
threshold_df.to_csv(output_summary_file, index=False)

print(f"Saved similarity thresholds to {output_summary_file}")



### Create unique solute list from saved CSVs ###

# Set folder paths
samples_folder = Path('data/appdata/samples')
unique_folder = samples_folder / 'unique_solutes'
unique_folder.mkdir(exist_ok=True)

# Find all similarity CSV files in the folder
similarity_files = glob(str(samples_folder / '*_samples.csv'))

# Datasets to process
datasets = ['fda', 'fda_i', 'surfs', 'pollutants', 'pigs', 'coconut',
            'genotoxic', 'ppps', 'catalyst', 'uspto_p', 'uspto_r', 'uspto_i', 'retro']

# Loop through each dataset
for dset in datasets:
    unique_solutes = set()

    # Loop through all relevant files containing this dataset name
    for file in similarity_files:
        if dset in Path(file).stem:
            df = pd.read_csv(file)

            # Look for columns like 'input_solute_fda', 'input_solute_catalyst', etc.
            column_name = f'input_solute_{dset}'
            if column_name in df.columns:
                unique_solutes.update(df[column_name].dropna().unique())

    # Save unique solutes to CSV if any were found
    if unique_solutes:
        out_path = unique_folder / f'{dset}_unique_solutes.csv'
        pd.Series(sorted(unique_solutes), name='input_solute').to_csv(out_path, index=False)
    
print("All similarity group samples saved.")


## REJECTION INPUT 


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


# SOLUBILITY INPUT

import numpy as np
import pandas as pd

# ALL SOLUTES IN ALL SOLVENTS + HEPTANE

unique_smiles = set()

datasets = ['fda', 'fda_i', 'surfs', 'pollutants', 'pigs', 'coconut',
            'genotoxic', 'ppps', 'catalyst', 'uspto_p', 'uspto_r', 'uspto_i', 'retro']

for dset in datasets:
    df = pd.read_csv('data/appdata/samples/unique_solutes/'+dset+'_unique_solutes.csv')
    unique_smiles.update(df['input_solute'].dropna().unique())

unique_smiles_df = pd.DataFrame({'solute_smiles': sorted(unique_smiles)})
unique_smiles_df.to_csv('data/appdata/solubility/input/all_unique_smiles.csv', index=False)