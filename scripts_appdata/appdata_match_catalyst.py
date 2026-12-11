from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdChemReactions

'''
WARNING: The following SMARTS patterns are intended for retrosynthetic analysis and may not be chemically accurate in all contexts. They are provided for educational purposes and should be used with caution in practical applications.
These templates do not represent fully valid retrosynthetic transformations. They are used only to match products to potential catalyst types.
'''

RETRO_SMARTS = {
    # 1. Aldol: ketone donor + aldehyde acceptor
    "retro_aldol_ketone_aldehyde": (
        "[C:1](=[O:2])([#6:6])-[C:3]-[C:4]([O:5])[#6:7]>>"
        "[C:1](=[O:2])([#6:6])-[C:3].[C:4](=[O:5])[#6:7]"
    ),

    # 2. Aldol: ketone donor + ketone acceptor
    "retro_aldol_ketone_ketone": (
        "[C:1](=[O:2])([#6:6])-[C:3]-[C:4]([O:5])([#6:7])[#6:8]>>"
        "[C:1](=[O:2])([#6:6])-[C:3].[C:4](=[O:5])([#6:7])[#6:8]"
    ),

    # 3. Aldol-like disconnection: ester-derived donor
    "retro_aldol_ester_donor": (
        "[C:1](=[O:2])([O:6][#6:7])-[C:3]-[C:4]([O:5])[#6:8]>>"
        "[C:1](=[O:2])([O:6][#6:7])-[C:3].[C:4](=[O:5])[#6:8]"
    ),

    # 4. Mannich: aldehyde-derived imine
    "retro_mannich_aldehyde_imine": (
        "[C:1](=[O:2])([#6:6])-[C:3]-[C:4]([N:5])[#6:7]>>"
        "[C:1](=[O:2])([#6:6])-[C:3].[C:4](=[N:5])[#6:7]"
    ),

    # 5. Mannich: N-substituted imine
    "retro_mannich_n_substituted_imine": (
        "[C:1](=[O:2])([#6:6])-[C:3]-[C:4]([N:5][#6:9])[#6:7]>>"
        "[C:1](=[O:2])([#6:6])-[C:3].[C:4](=[N:5][#6:9])[#6:7]"
    ),

    # 6. Mannich-like disconnection: ester-derived donor
    "retro_mannich_ester_donor": (
        "[C:1](=[O:2])([O:6][#6:7])-[C:3]-[C:4]([N:5])[#6:8]>>"
        "[C:1](=[O:2])([O:6][#6:7])-[C:3].[C:4](=[N:5])[#6:8]"
    ),
    "retro_michael_enone": (
        "[C:1]([C:6])[C:2][C:3](=[O:4])[#6:5]>>"
        "[C:1]=[C:2][C:3](=[O:4])[#6:5].[C:6]"
    ),

    # 2. Retro-Michael: α,β-unsaturated esters
    "retro_michael_ester": (
        "[C:1]([C:6])[C:2][C:3](=[O:4])[O:5][#6:7]>>"
        "[C:1]=[C:2][C:3](=[O:4])[O:5][#6:7].[C:6]"
    ),

    # 3. Retro-Michael: α,β-unsaturated amides
    "retro_michael_amide": (
        "[C:1]([C:6])[C:2][C:3](=[O:4])[N:5]>>"
        "[C:1]=[C:2][C:3](=[O:4])[N:5].[C:6]"
    ),

    # 4. Retro-Michael: activated alkenes bearing a nitrile
    "retro_michael_nitrile": (
        "[C:1]([C:6])[C:2][C:3]#[N:4]>>"
        "[C:1]=[C:2][C:3]#[N:4].[C:6]"
    ),

    # Benzoin: for aromatic benzoin products
    "retro_benzoin" : (
        "[c:1][C:2](=[O:3])-[C:4]([O:5])[c:6]>>"
        "[c:1][C:2]=[O:3].[c:6][C:4]=[O:5]"
    ),

    "retro_stetter": (
        "[#6:1][C:2](=[O:3])-[C:4]-[C:5]-"
        "[C:6](=[O:7])[#6:8]>>"
        "[#6:1][C:2]=[O:3]."
        "[C:4]=[C:5][C:6](=[O:7])[#6:8]"
    ),

    # Retro-imine addition: does not keep full nucleophile fragment, but can be used to identify potential imine precursors.
    "retro_imine_addition": (
        "[C:1]([N:2])([#6:3])[#6:4]>>"
        "[C:1](=[N:2])[#6:3].[#6:4]"
    ),

    # Very general
    "retro_aza_michael_center": (
        "[C:1]-[C:3]-[N:2]>>[C:1]=[C:3].[N:2]"
    ),

    # Very general
    "retro_alpha_amination_center": (
        "[C:1](=[O:2])-[C:3]-[N:4]>>"
        "[C:1](=[O:2])-[C:3].[N:4]"
    ),

    # Very general
    "retro_alpha_oxygenation_center": (
        "[C:1](=[O:2])-[C:3]-[O:4]>>"
        "[C:1](=[O:2])-[C:3].[O:4]"
    ),

    # Very general
    "retro_alpha_carbon_functionalization_center": (
        "[C:1](=[O:2])-[C:3]-[C:4]>>"
        "[C:1](=[O:2])-[C:3].[C:4]"
    )
}

MOTIFS = {
    "retro_imine_cyclization": "[N;r5]1~[C;r5]~[C;r5]~[C;r5]~[C;r5]1",
    "retro_aza_dies_alder_motif": "[N;r6]1~[C;r6]~[C;r6]~[C;r6]~[C;r6]~[C;r6]1",
    "retro_nhc_benzoin_motif": "[C:1](=[O:2])-[C:3]([O:4])",
    "retro_nhc_stetter_motif": "[C:1](=[O:2])-[C:3]-[C:4]-[C:5](=[O:6])",
}

CATALYST_SCAFFOLDS = {
    # 1. Proline / secondary-amine catalysts
    # Broad secondary amine; includes many non-proline structures.
    "secondary_amine": "[NX3;H1;!$(N-C=O)]",

    # Five-membered cyclic secondary amine, common in proline derivatives.
    "cyclic_secondary_amine": "[NX3;H1;R]1CCCC1",

    # 2. Cinchona-derived catalysts
    # Partial quinoline-like aromatic motif, NOT cinchona-specific.
    "quinoline": "c1ccc2ncccc2c1",

    # 3. NHC catalysts / precursors
    # Five-membered aromatic ring containing two nitrogens.
    # Broad motif; can match non-catalyst compounds too.
    "imidazole_ring": "[n;r5]1[c;r5][c;r5][n;r5][c;r5]1",

    # 4. Chiral phosphoric acids
    # P=O, one P-OH and two P-O-aryl connections.
    # Useful for many BINOL-derived phosphoric acids.
    "phosphoric_acid_aryl": "[P](=O)([OX2H])([OX2][c])([OX2][c])",

    # 5. Thiourea
    "thiourea": "[NX3][CX3](=[SX1])[NX3]",
    "urea": "[NX3][CX3](=[OX1])[NX3]",

    # 6. Tertiary amine catalysts
    # Excludes many amides, but remains a broad functional-group query.
    "tertiary_amine": "[NX3;H0;!$(N-C=O);!$([N+])] ",

    # 11. Camphor-/camphorsulfonyl-related catalysts
    # Sulfonamide motif only; does not identify the camphor scaffold.
    "sulfonamide": "[SX4](=O)(=O)[NX3]",
    "quinidine": "C1(CC2CCN1CC2)Cc3c4ccccc4ncc3",
    "calix-arene": "Oc1c(Cc2cccc(C3)c2O)cccc1Cc4c(O)c(Cc5c(O)c3ccc5)ccc4",
    "acridinium": "C[n+]1c2ccccc2cc3ccccc13",
    "squaramide": "O=c(cc1N)c1=O",
    "thiosquaramide": "S=c(cc1N)c1=S",
    "amphorsulfon": "CC1(C)C2(CCC1CC2)CS(Nc3ncccc3)(=O)=O",
    "binol": "Oc(cc1)c(c2c(O)ccc3c2cccc3)c4c1cccc4",
    "proline": "C[CH]1NCCC1",
    "imidazolidinone": "O=C1NCCN1",
}

SCAFFOLD_RANK = {
    # 0: Highly distinctive catalyst architectures / specialized motifs
    0: (
        "calix-arene",
        "thiosquaramide",
        "squaramide",
        "acridinium",
    ),

    # 1: Recognizable catalyst scaffolds and chiral catalytic architectures
    1: (
        "quinidine",
        "proline",
        "imidazolidinone",
        "phosphoric_acid_aryl",
        "binol",
        "amphorsulfon",
    ),

    # 2: Catalytically relevant but less structurally distinctive motifs
    2: (
        "thiourea",
        "urea",
        "sulfonamide",
        "imidazole_ring",
        "quinoline",
    ),

    # 3: Generic functional groups / broadly occurring amine motifs
    3: (
        "tertiary_amine",
        "cyclic_secondary_amine",
        "secondary_amine",
    ),
}

######### Categorize OSCAR and Mannich catalysts #########

CATALYST_INPUTS = [
    {
        "input": Path(
            "data/appdata/all_unique/"
            "all_unique_solute_smiles_catalyst.csv"
        ),
        "smiles_column": "solute_smiles",
        "output": Path(
            "data/appdata/all_unique/"
            "all_unique_solute_smiles_catalyst_labelled.csv"
        ),
    },
    {
        "input": Path(
            "data/appdata/external_data/mannich_dataset.csv"
        ),
        "smiles_column": "organocatalyst",
        "output": Path(
            "data/appdata/external_data/"
            "mannich_dataset_labelled.csv"
        ),
    },
]

# ============================================================
# Compile scaffold patterns
# ============================================================

def compile_scaffolds(scaffolds):
    """
    Compile each entry as SMARTS first, then as SMILES if necessary.

    SMARTS entries are treated as substructure queries.
    SMILES entries are converted to molecular query patterns.
    Invalid entries raise an error rather than being silently skipped.
    """
    compiled = {}

    for label, pattern in scaffolds.items():
        query = Chem.MolFromSmarts(pattern)

        if query is None:
            reference_mol = Chem.MolFromSmiles(pattern)

            if reference_mol is None:
                raise ValueError(
                    f"Invalid SMARTS/SMILES for {label}: {pattern}"
                )

            query = reference_mol

        compiled[label] = query

    return compiled


COMPILED_SCAFFOLDS = compile_scaffolds(CATALYST_SCAFFOLDS)


# ============================================================
# Classification
# ============================================================

def classify_catalyst(smiles):
    """
    Return all matching scaffold labels joined by semicolons.

    Missing or invalid SMILES return an empty label.
    """
    if pd.isna(smiles) or not str(smiles).strip():
        return ""

    mol = Chem.MolFromSmiles(str(smiles).strip())

    if mol is None:
        return "unrecognized"

    labels = [
        label
        for label, query in COMPILED_SCAFFOLDS.items()
        if mol.HasSubstructMatch(query)
    ]

    if labels == []:
        return "other"
    else:
        return ";".join(labels)


# ============================================================
# Process CSV files
# ============================================================

def process_csv(input_path, smiles_column, output_path):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    if smiles_column not in df.columns:
        raise KeyError(
            f"Column '{smiles_column}' not found in {input_path}. "
            f"Available columns: {list(df.columns)}"
        )

    df["catalyst_labels"] = df[smiles_column].apply(classify_catalyst)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    n_total = len(df)
    n_labelled = (df["catalyst_labels"] != "").sum()
    n_unlabelled = n_total - n_labelled

    print(f"\nProcessed: {input_path}")
    print(f"Saved to:  {output_path}")
    print(f"Total rows: {n_total}")
    print(f"Labelled:   {n_labelled}")
    print(f"Unlabelled: {n_unlabelled}")

    print("\nMost common labels:")
    print(
        df.loc[df["catalyst_labels"] != "", "catalyst_labels"]
        .value_counts()
        .head(10)
        .to_string()
    )


def categorize_catalysts():
    for config in CATALYST_INPUTS:
        process_csv(
            input_path=config["input"],
            smiles_column=config["smiles_column"],
            output_path=config["output"],
        )


#### CHECK FOR API PRODUCING MANNICH REACTIONS ####

def canonicalize_smiles(smiles):
    """Convert a valid SMILES string to canonical isomeric SMILES."""
    if pd.isna(smiles) or not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_fda_molecule_set(fda_file, smiles_column="solute_smiles"):
    """Load FDA-listed molecules and return their canonical SMILES."""
    fda_df = pd.read_csv(fda_file)

    if smiles_column not in fda_df.columns:
        raise ValueError(
            f"Column '{smiles_column}' not found in {fda_file}. "
            f"Available columns: {list(fda_df.columns)}"
        )

    canonical_smiles = fda_df[smiles_column].map(canonicalize_smiles)
    fda_molecules = set(canonical_smiles.dropna())

    print(f"Loaded {len(fda_molecules)} unique FDA-listed molecular structures.")

    return fda_molecules


def label_api_producing(
    mannich_file,
    fda_file,
    product_column="product",
    fda_smiles_column="solute_smiles",
):
    """
    Label Mannich reactions according to whether their products
    match molecules in the FDA dataset.

    Adds/overwrites the 'api_producing' column:
        1 = product matches an FDA-listed molecule
        0 = no match, including invalid or missing product SMILES
    """
    mannich_df = pd.read_csv(mannich_file)

    if product_column not in mannich_df.columns:
        raise ValueError(
            f"Column '{product_column}' not found in {mannich_file}. "
            f"Available columns: {list(mannich_df.columns)}"
        )

    fda_molecules = load_fda_molecule_set(
        fda_file,
        smiles_column=fda_smiles_column,
    )

    product_canonical = mannich_df[product_column].map(canonicalize_smiles)

    mannich_df["api_producing"] = product_canonical.map(
        lambda smiles: int(smiles in fda_molecules)
        if smiles is not None
        else 0
    )

    # Overwrite the existing labelled Mannich file.
    mannich_df.to_csv(mannich_file, index=False)

    print(f"Saved labelled Mannich dataset to: {mannich_file}")
    print("API-producing label counts:")
    print(mannich_df["api_producing"].value_counts().sort_index().to_string())


def mannich_labelling():
    mannich_file = (
        "data/appdata/external_data/mannich_dataset_labelled.csv"
    )
    fda_file = (
        "data/appdata/all_unique/all_unique_solute_smiles_fda.csv"
    )

    label_api_producing(
        mannich_file=mannich_file,
        fda_file=fda_file,
        product_column="product",
        fda_smiles_column="solute_smiles",
    )


###### FDA PAIRING #######
# Collect API producing Mannich reactions.
# Run retro matching on FDA. For each reaction hit choose randomly selected OSCAR catalyst from the corresponding category. If no catalyst is found, return None.

###### GENERAL SYNTHETIC PAIRING #######
# Consider collecting USPTO-C listed organocatalytic reactions - not a big chance for this.
# Collect non-API producing Mannich reactions.
# Run retro matching on USPTO-P. For each reaction hit choose randomly selected OSCAR catalyst from the corresponding category. If no catalyst is found, return None.

##### RETRO MATCHING VALIDATION #####

def canonicalize_smiles(smiles):
    """Return canonical isomeric SMILES, or None for invalid input."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )

def compile_motifs(motifs):
    """Compile product motifs as RDKit SMARTS queries."""
    compiled = {}

    for name, smarts in motifs.items():
        query = Chem.MolFromSmarts(smarts)

        if query is None:
            raise ValueError(
                f"Invalid motif SMARTS for '{name}': {smarts}"
            )

        compiled[name] = query

    print(f"Compiled {len(compiled)} structural motifs.")
    return compiled


def detect_product_motifs(product_smiles, compiled_motifs):
    """Return motif labels matching a product SMILES."""
    product = Chem.MolFromSmiles(product_smiles)

    if product is None:
        return []

    matches = []

    for name, query in compiled_motifs.items():
        if product.HasSubstructMatch(query):
            matches.append(name)

    return matches



def load_unique_products(smiles_file):
    """
    Load FDA or USPTO-P products, deduplicating by canonical SMILES.

    FDA column: solute_smiles
    USPTO-P column: product_smiles

    Returns a sorted list of unique canonical product SMILES.
    """
    df = pd.read_csv(smiles_file)

    if "solute_smiles" in df.columns:
        smiles_column = "solute_smiles"
    elif "product_smiles" in df.columns:
        smiles_column = "product_smiles"
    else:
        raise ValueError(f"Column 'solute_smiles' or 'product_smiles' missing from {smiles_file}")

    # Deduplicate products by molecular structure.
    smiles = (
        df[smiles_column]
        .map(canonicalize_smiles)
        .dropna()
        .drop_duplicates()
    )

    # Combine both datasets and deduplicate across the combined set.
    unique_products = sorted(set(smiles))

    print(f"Unique structures: {len(unique_products)}")

    return unique_products


def compile_retro_reactions(retro_smarts):
    """Compile and validate all retrosynthetic reaction SMARTS."""
    compiled = {}

    for name, smarts in retro_smarts.items():
        # Support a single-element tuple containing a SMARTS string.
        if isinstance(smarts, tuple):
            if len(smarts) != 1:
                raise ValueError(
                    f"Expected one SMARTS string for reaction '{name}'."
                )
            smarts = smarts[0]

        rxn = rdChemReactions.ReactionFromSmarts(smarts)

        if rxn is None:
            raise ValueError(
                f"Invalid reaction SMARTS for '{name}': {smarts}"
            )

        errors, warnings = rxn.Validate()

        if errors:
            raise ValueError(
                f"Reaction '{name}' has {errors} validation error(s): "
                f"{smarts}"
            )

        if warnings:
            print(
                f"Warning: reaction '{name}' has "
                f"{warnings} validation warning(s)."
            )

        rxn.Initialize()
        compiled[name] = rxn

    print(f"Compiled {len(compiled)} retrosynthetic rules.")
    return compiled


def retrosynthesize(product_smiles, reaction, max_products=1000):
    """
    Apply one compiled retrosynthetic reaction to one product.

    Returns unique precursor sets as dot-separated canonical SMILES.
    Invalid or unsanitizable outcomes are discarded.
    """
    product = Chem.MolFromSmiles(product_smiles)

    if product is None:
        return []

    try:
        outcomes = reaction.RunReactants(
            (product,),
            maxProducts=max_products,
        )
    except Exception:
        return []

    precursor_sets = set()

    for outcome in outcomes:
        components = []
        valid = True

        for mol in outcome:
            # Remove atom-map labels from the generated precursors.
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)

            try:
                Chem.SanitizeMol(mol)

                # Flatten disconnected components if an output molecule
                # itself contains multiple fragments.
                precursor_smiles = Chem.MolToSmiles(
                    mol,
                    canonical=True,
                    isomericSmiles=True,
                )

                components.extend(precursor_smiles.split("."))

            except Exception:
                valid = False
                break

        if valid and components:
            # Sorting ensures the same precursor set has one representation,
            # irrespective of the order in which RDKit generated it.
            precursor_sets.add(".".join(sorted(components)))

    return sorted(precursor_sets)


def generate_retro_candidates(
    products,
    retro_smarts,
    motifs,
    output_file,
    max_products=1000,
):
    """
    Generate retrosynthetic candidates and annotate each product
    with matching structural motifs.

    A product can generate multiple rows for distinct reaction
    classes or precursor sets.

    Products with motif matches but no retrosynthetic outcomes
    are retained with empty rxn_label and retro_precursors fields.
    """
    reactions = compile_retro_reactions(retro_smarts)
    compiled_motifs = compile_motifs(motifs)

    records = set()
    matched_product_count = 0
    motif_matched_count = 0

    for i, product_smiles in enumerate(products, start=1):
        motif_labels = detect_product_motifs(
            product_smiles,
            compiled_motifs,
        )
        motif_string = ";".join(motif_labels)

        if motif_labels:
            motif_matched_count += 1

        product_matched = False

        for rxn_label, reaction in reactions.items():
            precursor_sets = retrosynthesize(
                product_smiles,
                reaction,
                max_products=max_products,
            )

            for precursors in precursor_sets:
                records.add((
                    product_smiles,
                    rxn_label,
                    precursors,
                    motif_string,
                ))
                product_matched = True

        # Retain products identified by motifs even if no reaction
        # SMARTS produced precursor candidates.
        if not product_matched and motif_labels:
            records.add((
                product_smiles,
                "",
                "",
                motif_string,
            ))

        if product_matched:
            matched_product_count += 1

        if i % 1000 == 0:
            print(f"Processed {i:,}/{len(products):,} products.")

    output_df = pd.DataFrame(
        sorted(records),
        columns=[
            "product_smiles",
            "rxn_label",
            "retro_precursors",
            "motif_labels",
        ],
    )

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print("\nRetrosynthesis and motif annotation complete.")
    print(f"Products processed: {len(products):,}")
    print(
        "Products with retrosynthetic candidates: "
        f"{matched_product_count:,}"
    )
    print(f"Products matching at least one motif: {motif_matched_count:,}")
    print(f"Output records: {len(output_df):,}")
    print(f"Saved to: {output_path}")

    return output_df

#### CATALYST MATCHING #####

'''
GENERAL GUIDELINE FOR CATALYST MATCHING:
Aldol, Mannich reactions: Proline / secondary amine catalysts
Michael addition: secondary amine catalysts, cinchona-derived catalysts, thiourea / squaramide catalysts
Benzoin, Stetter reactions: NHC catalysts / precursors
Imine and Aza-heterocycling chemistry: chiral phosphoric acids, tertiary amine catalysts, imidazolidinone catalysts
Carbonyl functionalization: iminium, enamine organocatalysts
'''

RXN_CATALYST_MAP = {
    # Aldol reactions
    "retro_aldol_ketone_aldehyde": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
    },

    "retro_aldol_ketone_ketone": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
    },

    "retro_aldol_ester_donor": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
    },

    # Mannich reactions
    "retro_mannich_aldehyde_imine": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    "retro_mannich_n_substituted_imine": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    "retro_mannich_ester_donor": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    # Michael additions
    "retro_michael_enone": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    "retro_michael_ester": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    "retro_michael_amide": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    "retro_michael_nitrile": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    # NHC-associated transformations
    "retro_benzoin": {
        "imidazole_ring",
        "tertiary_amine"
    },

    "retro_stetter": {
        "imidazole_ring",
        "tertiary_amine"
    },

    # Addition to imines
    "retro_imine_addition": {
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "tertiary_amine",
        "urea",
        "thiosquaramide",
    },

    # Aza-Michael addition
    "retro_aza_michael_center": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "tertiary_amine",
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
        "quinidine",
        "urea",
        "thiosquaramide",
    },

    # Alpha functionalization
    "retro_alpha_amination_center": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
        "tertiary_amine",
    },

    "retro_alpha_oxygenation_center": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
        "tertiary_amine",
    },

    "retro_alpha_carbon_functionalization_center": {
        "secondary_amine",
        "cyclic_secondary_amine",
        "proline",
        "imidazolidinone",
        "tertiary_amine",
        "phosphoric_acid_aryl",
    },
}

# Motifs provide supporting evidence, not confirmed reaction assignments.
MOTIF_CATALYST_MAP = {
    "retro_imine_cyclization": {
        "secondary_amine",
        "tertiary_amine",
        "phosphoric_acid_aryl",
    },

    "retro_aza_dies_alder_motif": {
        "phosphoric_acid_aryl",
        "thiourea",
        "squaramide",
    },

    "retro_nhc_benzoin_motif": {
        "imidazole_ring",
    },

    "retro_nhc_stetter_motif": {
        "imidazole_ring",
    },
}

def parse_labels(value):
    """Convert a comma/semicolon/pipe-separated label field into a list."""
    if pd.isna(value) or not str(value).strip():
        return []

    if isinstance(value, (list, tuple, set)):
        return list(value)

    return [
        item.strip()
        for item in str(value).replace(";", ",").replace("|", ",").split(",")
        if item.strip()
    ]


def get_candidate_labels(
    rxn_label,
    motif_labels,
    rxn_catalyst_map,
    motif_catalyst_map,
):
    """
    Prefer catalyst labels associated with matched product motifs.

    If at least one matched motif has mapped catalyst labels, use the
    union of those motif-associated labels. Otherwise, fall back to the
    reaction-associated labels.
    """
    matched_motifs = parse_labels(motif_labels)

    motif_candidates = set()
    for motif in matched_motifs:
        motif_candidates.update(motif_catalyst_map.get(motif, set()))

    if motif_candidates:
        return sorted(motif_candidates), "motif"

    reaction_candidates = set(
        rxn_catalyst_map.get(rxn_label, set())
    )

    if reaction_candidates:
        return sorted(reaction_candidates), "reaction"

    return [], "none"


# ---------------------------------------------------------------------
# Input validation and catalyst sampling
# ---------------------------------------------------------------------

def validate_columns(df, required_columns, file_path):
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in {file_path}: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )


def prepare_catalyst_pool(catalyst_file):
    catalysts = pd.read_csv(catalyst_file)

    validate_columns(
        catalysts,
        [CATALYST_SMILES_COLUMN, "catalyst_labels"],
        catalyst_file,
    )

    catalysts = catalysts[
        [CATALYST_SMILES_COLUMN, "catalyst_labels"]
    ].copy()

    catalysts[CATALYST_SMILES_COLUMN] = (
        catalysts[CATALYST_SMILES_COLUMN]
        .astype("string")
        .str.strip()
    )

    catalysts["catalyst_labels"] = (
        catalysts["catalyst_labels"]
        .astype("string")
        .str.strip()
    )

    catalysts = catalysts.dropna(
        subset=[CATALYST_SMILES_COLUMN, "catalyst_labels"]
    )

    catalysts = catalysts[
        (catalysts[CATALYST_SMILES_COLUMN] != "")
        & (catalysts["catalyst_labels"] != "")
    ]

    catalysts = catalysts.drop_duplicates(
        subset=[CATALYST_SMILES_COLUMN, "catalyst_labels"]
    )

    # Split on semicolons, preserving underscores within individual labels.
    catalysts["individual_labels"] = (
        catalysts["catalyst_labels"].str.split(";")
    )

    catalyst_by_label = {}

    for _, row in catalysts.iterrows():
        smiles = row[CATALYST_SMILES_COLUMN]
        original_labels = row["catalyst_labels"]

        labels = {
            label.strip()
            for label in row["individual_labels"]
            if label.strip()
        }

        for label in labels:
            catalyst_by_label.setdefault(label, []).append(
                {
                    "smiles": smiles,
                    "catalyst_labels": original_labels,
                }
            )

    # Remove duplicate entries and sort for reproducibility.
    for label in catalyst_by_label:
        unique_entries = {
            (entry["smiles"], entry["catalyst_labels"])
            for entry in catalyst_by_label[label]
        }

        catalyst_by_label[label] = [
            {
                "smiles": smiles,
                "catalyst_labels": original_labels,
            }
            for smiles, original_labels in sorted(unique_entries)
        ]

    return catalyst_by_label


def sample_catalysts_for_products(
    input_file,
    output_file,
    catalyst_pool,
    rxn_catalyst_map,
    motif_catalyst_map,
    seed=42,
):
    products = pd.read_csv(input_file)

    PRODUCT_COLUMN = "product_smiles"
    REACTION_COLUMN = "rxn_label"
    PRECURSORS_COLUMN = "retro_precursors"
    MOTIFS_COLUMN = "motif_labels"

    validate_columns(
        products,
        [
            PRODUCT_COLUMN,
            REACTION_COLUMN,
            PRECURSORS_COLUMN,
            MOTIFS_COLUMN,
        ],
        input_file,
    )

    # One reproducible random generator per dataset.
    rng = __import__("random").Random(seed)

    output_rows = []
    missing_labels = set()

    for _, product_row in products.iterrows():
        product_smiles = product_row[PRODUCT_COLUMN]
        rxn_label = product_row[REACTION_COLUMN]
        precursors = product_row[PRECURSORS_COLUMN]
        motif_labels = product_row[MOTIFS_COLUMN]

        if pd.isna(rxn_label):
            rxn_label = ""

        candidate_labels, selection_basis = get_candidate_labels(
            rxn_label=rxn_label,
            motif_labels=motif_labels,
            rxn_catalyst_map=rxn_catalyst_map,
            motif_catalyst_map=motif_catalyst_map,
        )

        for catalyst_label in candidate_labels:
            pool = catalyst_pool.get(catalyst_label, [])

            if not pool:
                missing_labels.add(catalyst_label)
                continue

            sampled_catalyst = rng.choice(pool)

            output_rows.append(
                {
                    "product_smiles": product_smiles,
                    "rxn_label": rxn_label,
                    "retro_precursors": precursors,
                    "motif_labels": motif_labels,

                    # Original complete label string from catalyst dataset
                    "catalyst_labels": sampled_catalyst["catalyst_labels"],

                    # Individual label responsible for catalyst selection
                    "catalyst_label_selected": catalyst_label,

                    "sampled_catalyst_smiles": sampled_catalyst["smiles"],
                    "selection_basis": selection_basis,
                }
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    output_columns = [
        "product_smiles",
        "rxn_label",
        "retro_precursors",
        "motif_labels",
        "catalyst_labels",
        "catalyst_label_selected",
        "sampled_catalyst_smiles",
        "selection_basis",
    ]

    output_df = pd.DataFrame(output_rows, columns=output_columns)
    output_df.to_csv(output_file, index=False)

    print(f"\nInput: {input_file}")
    print(f"Product–reaction records: {len(products):,}")
    print(f"Sampled catalyst records: {len(output_df):,}")
    print(f"Products with no eligible catalyst: "
          f"{products[PRODUCT_COLUMN].nunique() - output_df['product_smiles'].nunique():,}")
    print(f"Output saved to: {output_file}")

    if missing_labels:
        print(
            "Warning: these mapped labels had no matching catalysts "
            "in the labelled dataset:"
        )
        for label in sorted(missing_labels):
            print(f"  - {label}")

    return output_df

### MERGING ####

# ---------------------------------------------------------------------
# Prepare retro-analysis records
# ---------------------------------------------------------------------


MERGED_OUTPUT_COLUMNS = [
    "product_smiles",
    "rxn_label",
    "reactants",
    "motif_labels",
    "catalyst_labels",
    "catalyst_label_selected",
    "catalyst_smiles",
    "selection_basis",
    "source",
]


def prepare_retro_records(retro_file):
    """Convert retro-analysis output to the common merged schema."""

    retro = pd.read_csv(retro_file)

    retro = retro.rename(
        columns={
            "retro_precursors": "reactants",
            "sampled_catalyst_smiles": "catalyst_smiles",
        }
    )

    retro["source"] = "retro_analysis"

    return retro[MERGED_OUTPUT_COLUMNS].copy()


# ---------------------------------------------------------------------
# Prepare Mannich records
# ---------------------------------------------------------------------

def prepare_mannich_records(mannich_file, api_column, api_value):
    """
    Convert labelled Mannich records to the common merged schema.

    api_column:
        Column identifying API-producing reactions.

    api_value:
        Value identifying API-producing records. For example, "True",
        "Yes", or "API", depending on the dataset.
    """

    mannich = pd.read_csv(mannich_file)

    required_columns = [
        "product",
        "electrophile",
        "nucleophile",
        "catalyst_labels",
        "organocatalyst",
        api_column,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in mannich.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in {mannich_file}: {missing_columns}\n"
            f"Available columns: {mannich.columns.tolist()}"
        )

    # Normalize the API indicator for comparison.
    api_mask = (
        mannich[api_column]
        .astype("string")
        .str.strip()
        .str.casefold()
        .eq(str(api_value).strip().casefold())
    )

    # Exclude records with missing API classification.
    classified = mannich[mannich[api_column].notna()].copy()
    api_mask = api_mask.loc[classified.index]

    # FDA: API-producing Mannich records.
    # USPTO: all other classified Mannich records.
    api_records = classified.loc[api_mask].copy()
    non_api_records = classified.loc[~api_mask].copy()

    def convert_records(df):
        """Map Mannich columns to the common output schema."""

        result = pd.DataFrame(index=df.index)

        result["product_smiles"] = df["product"]
        result["rxn_label"] = "Mannich"

        result["reactants"] = (
            df["electrophile"].fillna("").astype(str)
            + "."
            + df["nucleophile"].fillna("").astype(str)
        )

        result["motif_labels"] = "N/A"
        result["catalyst_labels"] = df["catalyst_labels"]
        result["catalyst_label_selected"] = df["catalyst_label_selected"]
        result["catalyst_smiles"] = df["organocatalyst"]
        result["selection_basis"] = "N/A"
        result["source"] = "mannich_dataset"

        return result[MERGED_OUTPUT_COLUMNS]

    return (
        convert_records(api_records),
        convert_records(non_api_records),
    )


# ---------------------------------------------------------------------
# Merge and save complete datasets
# ---------------------------------------------------------------------

def select_primary_catalyst_label(
    file_path,
    scaffold_rank=SCAFFOLD_RANK,
    random_state=None,
):
    """
    Selects a primary catalyst label based on SCAFFOLD_RANK.

    If multiple labels share the highest priority (lowest rank),
    one is selected randomly.

    Saves the result in 'catalyst_label_selected' and overwrites
    the original CSV.
    """
    df = pd.read_csv(file_path)
    rng = np.random.default_rng(random_state)

    # Map each label to its rank
    label_to_rank = {
        label: rank
        for rank, labels in scaffold_rank.items()
        for label in labels
    }

    def select_label(labels):
        if pd.isna(labels) or not str(labels).strip():
            return np.nan

        available_labels = [
            label.strip()
            for label in str(labels).split(";")
            if label.strip() in label_to_rank
        ]

        if not available_labels:
            return np.nan

        # Find the highest-priority rank
        best_rank = min(label_to_rank[label] for label in available_labels)

        # Randomly select among labels sharing that rank
        candidates = [
            label for label in available_labels
            if label_to_rank[label] == best_rank
        ]

        return rng.choice(candidates)

    df["catalyst_label_selected"] = df["catalyst_labels"].apply(
        select_label
    )

    df.to_csv(file_path, index=False)

    return

def merge_catalyst_datasets(
    fda_retro_file,
    uspto_retro_file,
    mannich_file,
    fda_output_file,
    uspto_output_file,
    api_column,
    api_value,
):
    """Merge retro-analysis samples with the appropriate Mannich records."""

    # Retro-analysis records
    fda_retro = prepare_retro_records(fda_retro_file)
    uspto_retro = prepare_retro_records(uspto_retro_file)

    # Mannich records split by API-producing status
    mannich_api, mannich_non_api = prepare_mannich_records(
        mannich_file=mannich_file,
        api_column=api_column,
        api_value=api_value,
    )

    # Combine datasets
    fda_complete = pd.concat(
        [fda_retro, mannich_api],
        ignore_index=True,
    )

    uspto_complete = pd.concat(
        [uspto_retro, mannich_non_api],
        ignore_index=True,
    )

    # Ensure consistent column order
    fda_complete = fda_complete[MERGED_OUTPUT_COLUMNS]
    uspto_complete = uspto_complete[MERGED_OUTPUT_COLUMNS]

    # Save outputs
    fda_output_file.parent.mkdir(parents=True, exist_ok=True)
    uspto_output_file.parent.mkdir(parents=True, exist_ok=True)

    fda_complete.to_csv(fda_output_file, index=False)
    uspto_complete.to_csv(uspto_output_file, index=False)

    # Summary
    print("\n--- FDA catalyst dataset ---")
    print(f"Retro-analysis records: {len(fda_retro):,}")
    print(f"Mannich API records:    {len(mannich_api):,}")
    print(f"Total records:          {len(fda_complete):,}")
    print(f"Saved to: {fda_output_file}")

    print("\n--- USPTO-P catalyst dataset ---")
    print(f"Retro-analysis records: {len(uspto_retro):,}")
    print(f"Mannich non-API records: {len(mannich_non_api):,}")
    print(f"Total records:           {len(uspto_complete):,}")
    print(f"Saved to: {uspto_output_file}")

    return fda_complete, uspto_complete


##### MAIN ######

if __name__ == "__main__":
    RANDOM_SEED = 42
    categorize_catalysts()
    mannich_labelling()

    fda_file = (
        "data/appdata/all_unique/all_unique_solute_smiles_fda.csv"
    )
    uspto_file = (
        "data/appdata/uspto50k/reactant_product_pairs.csv"
    )
    fda_retro_file = (
        "data/appdata/matching_catalyst/fda_organocatalytic_retro_candidates.csv"
    )
    uspto_retro_file = (

        "data/appdata/matching_catalyst/uspto_p_organocatalytic_retro_candidates.csv"
    )

    # fda_products = load_unique_products(
    #     smiles_file=fda_file,
    # )
    # uspto_products = load_unique_products(
    #     smiles_file=uspto_file,
    # )

    # generate_retro_candidates(
    #     products=fda_products,
    #     retro_smarts=RETRO_SMARTS,
    #     motifs=MOTIFS,
    #     output_file=fda_retro_file,
    #     max_products=10,
    # )

    # generate_retro_candidates(
    #     products=uspto_products,
    #     retro_smarts=RETRO_SMARTS,
    #     motifs=MOTIFS,
    #     output_file=uspto_retro_file,
    #     max_products=10,
    # )

    CATALYST_FILE = Path(
        "data/appdata/all_unique/"
        "all_unique_solute_smiles_catalyst_labelled.csv"
    )

    FDA_OUTPUT_FILE = Path(
        "data/appdata/matching_catalyst/fda_catalyst_samples.csv"
    )

    USPTO_OUTPUT_FILE = Path(
        "data/appdata/matching_catalyst/uspto_p_catalyst_samples.csv"
    )

    CATALYST_SMILES_COLUMN = "solute_smiles"
    CATALYST_LABEL_COLUMN = "catalyst_labels"

    catalyst_pool = prepare_catalyst_pool(CATALYST_FILE)

    print("Catalyst counts by label:")

    for label, catalysts in sorted(
        catalyst_pool.items(),
        key=lambda x: len(x[1]),
        reverse=True,
    ):
        print(f"{label}: {len(catalysts):,}")

    sample_catalysts_for_products(
        input_file=fda_retro_file,
        output_file=FDA_OUTPUT_FILE,
        catalyst_pool=catalyst_pool,
        rxn_catalyst_map=RXN_CATALYST_MAP,
        motif_catalyst_map=MOTIF_CATALYST_MAP,
        seed=RANDOM_SEED,
    )

    sample_catalysts_for_products(
        input_file=uspto_retro_file,
        output_file=USPTO_OUTPUT_FILE,
        catalyst_pool=catalyst_pool,
        rxn_catalyst_map=RXN_CATALYST_MAP,
        motif_catalyst_map=MOTIF_CATALYST_MAP,
        seed=RANDOM_SEED,
    )

    MANNICH_FILE = Path(
        "data/appdata/external_data/mannich_dataset_labelled.csv"
    )

    FDA_MERGED_FILE = Path(
        "data/appdata/matching_catalyst/fda_catalyst_samples_complete.csv"
    )

    USPTO_MERGED_FILE = Path(
        "data/appdata/matching_catalyst/uspto_p_catalyst_samples_complete.csv"
    )

    select_primary_catalyst_label(
        MANNICH_FILE,
        random_state=42,
    )

    fda_complete, uspto_complete = merge_catalyst_datasets(
        fda_retro_file=FDA_OUTPUT_FILE,
        uspto_retro_file=USPTO_OUTPUT_FILE,
        mannich_file=MANNICH_FILE,
        fda_output_file=FDA_MERGED_FILE,
        uspto_output_file=USPTO_MERGED_FILE,
        api_column="api_producing",
        api_value=1,
    )