'''
Genotoxic impurity matching

Always classify genotoxins based on GENOTOXIC_IMPURITY_SMARTS. 
1. Categorize pre-collected genotoxic impurities based on SMARTS patterns. If no SMARTS match is found, classify as "other".

FDA
2. Go through FDA-Retro and FDA-I datasets. For each record:
a) check for genotoxic matches in dataset, b) if not found: substructure-based pairing using GENOTOXIC_IMPURITY_SMARTS.
Collect into an FDA-Genotoxic samples file.

Synthetic products
3. Go through USPTO-P and USPTO-I datasets. For each record:
a) check for genotoxic matches in dataset, b) if not found: substructure-based pairing using GENOTOXIC_IMPURITY_SMARTS.
Collect into an USPTO-Genotoxic samples file.

Retain all information in records.
'''

######

from pathlib import Path

import pandas as pd
from rdkit import Chem


# =====================================================================
# FILE PATHS
# =====================================================================

FDA_RETRO_FILE = Path(
    "data/appdata/retro/retrosynthesis_exploded_reactants.csv"
)

FDA_I_FILE = Path(
    "data/appdata/impurities/fda_fda_i_pairs.csv"
)

USPTO_P_FILE = Path(
    "data/appdata/uspto50k/reactant_product_pairs.csv"
)

USPTO_I_FILE = Path(
    "data/appdata/impurities/uspto_p_uspto_i_pairs.csv"
)

GENOTOXIC_IMPURITY_FILE = Path(
    "data/appdata/all_unique/all_unique_solute_smiles_exgenotoxic.csv"
)

FDA_OUTPUT_FILE = Path(
    "data/appdata/matching_genotoxic/fda_genotoxic_samples.csv"
)

USPTO_OUTPUT_FILE = Path(
    "data/appdata/matching_genotoxic/uspto_genotoxic_samples.csv"
)


# =====================================================================
# COLUMN DEFINITIONS
# =====================================================================

FDA_RETRO_COLUMNS = [
    "product_smiles",
    "reaction_name",
    "reactant",
]

FDA_I_COLUMNS = [
    "product_smiles",
    "impurity_smiles",
]

USPTO_P_COLUMNS = [
    "reactant_smiles",
    "product_smiles",
]

USPTO_I_COLUMNS = [
    "product_smiles",
    "impurity_smiles",
]

GENOTOXIC_IMPURITY_COLUMNS = [
    "solute_smiles",
]


# =====================================================================
# GENOTOXIC IMPURITY SMARTS
# =====================================================================

GENOTOXIC_IMPURITY_SMARTS = {
    "alkyl_halide": "[CX4][F,Cl,Br,I]",
    "dialkyl_sulfate": "[#6][OX2][SX4](=O)(=O)[OX2][#6]",
    "epoxide": "[O;r3]1[C;r3][C;r3]1",
    "hydrazine_candidate": "[NX3][NX3]",
    "hydrazine": "[NX3;!$(N-C=O)][NX3;!$(N-C=O)]",
    "tempo_candidate": "O[N]1[C][C][C][C][C]1",
    "aromatic_amine": "c[NX3;!$(N-C=O)]",
    "boronic_acid": "[BX3]([OX2H])[OX2H]",
    "sulfonate_ester": "[SX4](=O)(=O)([OX2][#6])[#6]",
}


# =====================================================================
# COMPILE SMARTS
# =====================================================================

COMPILED_SMARTS = {
    label: Chem.MolFromSmarts(smarts)
    for label, smarts in GENOTOXIC_IMPURITY_SMARTS.items()
}

invalid_smarts = [
    label
    for label, pattern in COMPILED_SMARTS.items()
    if pattern is None
]

if invalid_smarts:
    raise ValueError(f"Invalid SMARTS patterns: {invalid_smarts}")


# =====================================================================
# GENERAL HELPERS
# =====================================================================

def validate_columns(df, required_columns, file_path):
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {file_path}: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )


def canonicalize_smiles(smiles):
    """Return canonical isomeric SMILES, or None if invalid."""

    if pd.isna(smiles):
        return None

    mol = Chem.MolFromSmiles(str(smiles).strip())

    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )


# =====================================================================
# CLASSIFY GENOTOXIC IMPURITIES
# =====================================================================

def classify_genotoxicity(smiles):
    """
    Classify a molecule using GENOTOXIC_IMPURITY_SMARTS.

    Returns all matching categories.
    Returns ["other"] if no SMARTS pattern matches.
    """

    if pd.isna(smiles):
        return []

    mol = Chem.MolFromSmiles(str(smiles).strip())

    if mol is None:
        return []

    labels = [
        label
        for label, pattern in COMPILED_SMARTS.items()
        if mol.HasSubstructMatch(pattern)
    ]

    return labels if labels else ["other"]


# =====================================================================
# PREPARE PRE-COLLECTED GENOTOXIC IMPURITY SET
# =====================================================================

def prepare_genotoxic_impurity_set(file_path):
    """
    Load pre-collected genotoxic impurities and canonicalize SMILES.

    Returns:
        genotoxin_set: set of canonical SMILES
    """

    impurities = pd.read_csv(file_path)

    validate_columns(
        impurities,
        GENOTOXIC_IMPURITY_COLUMNS,
        file_path,
    )

    genotoxin_set = set(
        impurities["solute_smiles"]
        .apply(canonicalize_smiles)
        .dropna()
    )

    print(
        f"Pre-collected genotoxic impurities: "
        f"{len(genotoxin_set):,} unique canonical SMILES"
    )

    return genotoxin_set


# =====================================================================
# SCREEN RECORDS
# =====================================================================


def screen_dataset(
    file_path,
    required_columns,
    smiles_column,
    genotoxin_set,
):
    """
    Screen records for genotoxic impurities.

    Standardizes the relevant molecule SMILES into
    'impurity_smiles', while retaining all original columns.

    Adds:
        impurity_smiles
        genotoxicity_class
        match_basis
    """

    df = pd.read_csv(file_path)

    validate_columns(
        df,
        required_columns,
        file_path,
    )

    df = df.copy()

    # ---------------------------------------------------------
    # Standardize impurity SMILES column
    # ---------------------------------------------------------

    df["impurity_smiles"] = df[smiles_column]

    # ---------------------------------------------------------
    # Canonicalize SMILES
    # ---------------------------------------------------------

    df["_canonical_smiles"] = (
        df["impurity_smiles"].apply(canonicalize_smiles)
    )

    # ---------------------------------------------------------
    # Exact match against pre-collected genotoxic impurities
    # ---------------------------------------------------------

    exact_match = df["_canonical_smiles"].isin(genotoxin_set)

    # ---------------------------------------------------------
    # SMARTS-based classification
    # ---------------------------------------------------------

    df["genotoxicity_class"] = (
        df["impurity_smiles"]
        .apply(lambda x: ";".join(classify_genotoxicity(x)))
    )

    smarts_match = (
        df["genotoxicity_class"].notna()
        & (df["genotoxicity_class"] != "")
        & (df["genotoxicity_class"] != "other")
    )

    # ---------------------------------------------------------
    # Retain matching records
    # ---------------------------------------------------------

    keep = exact_match | smarts_match

    df = df.loc[keep].copy()

    # ---------------------------------------------------------
    # Record matching basis
    # ---------------------------------------------------------

    df["match_basis"] = [
        "exact_genotoxin_match" if exact else "smarts_match"
        for exact in exact_match.loc[df.index]
    ]

    both_match = (
        exact_match.loc[df.index]
        & smarts_match.loc[df.index]
    )

    df.loc[both_match, "match_basis"] = (
        "exact_genotoxin_match;smarts_match"
    )

    # ---------------------------------------------------------
    # Remove internal helper column
    # ---------------------------------------------------------

    df.drop(
        columns=["_canonical_smiles"],
        inplace=True,
    )

    print(f"\n--- {file_path.name} ---")
    print(f"Input records:    {len(pd.read_csv(file_path)):,}")
    print(f"Retained records: {len(df):,}")
    print(
        f"Discarded records: "
        f"{len(pd.read_csv(file_path)) - len(df):,}"
    )

    return df


# =====================================================================
# MAIN
# =====================================================================

def main():

    genotoxin_set = prepare_genotoxic_impurity_set(
        GENOTOXIC_IMPURITY_FILE
    )

    # -------------------------------------------------------------
    # FDA
    # -------------------------------------------------------------

    fda_retro = screen_dataset(
        file_path=FDA_RETRO_FILE,
        required_columns=FDA_RETRO_COLUMNS,
        smiles_column="reactant",
        genotoxin_set=genotoxin_set,
    )

    fda_i = screen_dataset(
        file_path=FDA_I_FILE,
        required_columns=FDA_I_COLUMNS,
        smiles_column="impurity_smiles",
        genotoxin_set=genotoxin_set,
    )

    fda_complete = pd.concat(
        [fda_retro, fda_i],
        ignore_index=True,
        sort=False,
    )

    FDA_OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fda_complete.to_csv(
        FDA_OUTPUT_FILE,
        index=False,
    )

    # -------------------------------------------------------------
    # USPTO
    # -------------------------------------------------------------

    uspto_p = screen_dataset(
        file_path=USPTO_P_FILE,
        required_columns=USPTO_P_COLUMNS,
        smiles_column="reactant_smiles",
        genotoxin_set=genotoxin_set,
    )

    uspto_i = screen_dataset(
        file_path=USPTO_I_FILE,
        required_columns=USPTO_I_COLUMNS,
        smiles_column="impurity_smiles",
        genotoxin_set=genotoxin_set,
    )

    uspto_complete = pd.concat(
        [uspto_p, uspto_i],
        ignore_index=True,
        sort=False,
    )

    USPTO_OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    uspto_complete.to_csv(
        USPTO_OUTPUT_FILE,
        index=False,
    )

    # -------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------

    print("\n===================================")
    print("GENOTOXIC IMPURITY SCREENING DONE")
    print("===================================")

    print(f"\nFDA records:   {len(fda_complete):,}")
    print(f"USPTO records: {len(uspto_complete):,}")

    print(f"\nFDA output:   {FDA_OUTPUT_FILE}")
    print(f"USPTO output: {USPTO_OUTPUT_FILE}")


if __name__ == "__main__":
    main()