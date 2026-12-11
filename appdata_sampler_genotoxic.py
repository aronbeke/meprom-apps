'''
Reproducible re-sampling of the genotoxic application cases.

Why this script exists
----------------------
`appdata_match_genotoxic.py` was re-run after false-positive genotoxins were
removed from the curated list. That shrank both genotoxic pools:

    FDA   : 5,541 -> 4,288 rows
    USPTO : 38,366 -> 33,402 rows

Re-running `appdata_sampler.py` wholesale would be wrong for two reasons:

1. It shares one `np.random.default_rng(42)` stream across every dataset, so a
   change in the genotoxic pool shifts every later draw and rewrites the
   catalyst / retro / coconut sample files too -- all of which are already
   predicted.
2. It selects with `df.sample(n)`, which is positional. Dropping the false
   positives renumbers the pool, so surviving rows get reshuffled even though
   they are still perfectly valid, needlessly inflating the set of molecules
   that need fresh rejection and solubility predictions.

This script therefore regenerates ONLY the two genotoxic sample files, plus the
deterministic post-processing that depends on them (similarity thresholds and
the per-dataset unique-solute lists).

Reproducibility design
----------------------
* FROZEN REUSE POOL. Rejection and solubility predictions are keyed by SMILES
  alone and pooled across all 13 datasets (see
  `appdata_process_solubility_inputs.py`), so the reuse pool is the global union
  of `unique_solutes/*.csv`. That union is snapshotted once to
  PREDICTED_FROZEN_FILE and read from there afterwards. Without the snapshot the
  second run would see a pool already widened by the first run and would not be
  reproducible.

* CONTENT-ADDRESSED RANKING. Every candidate row is ranked by a blake2b hash of
  its own (product, impurity) pair rather than by position in the dataframe.
  A row's rank depends only on its own content, so removing false positives
  elsewhere in the pool never reshuffles the rows that survive.

Selection strategy
------------------
PASS 1 -- exact-match coverage.
  Exact genotoxin matches are prioritised at the level of the GENOTOXIN, not the
  pair: taking all 2,407 exact USPTO rows costs ~2,113 new molecules, whereas
  covering all 305 distinct exact genotoxins costs 341 for the same coverage.
  This pass runs BEFORE class balancing because exact rows concentrate in
  `alkyl_halide` / `other` / `aromatic_amine`; under equal class allocation
  alone, USPTO exact coverage saturates at 165/305 even with an unlimited
  budget. For each exact genotoxin the cheapest partner product is chosen
  (already-predicted first, then the previously sampled pair, then by hash).

PASS 2 -- class-balanced fill, restricted to zero-cost rows.
  Equal allocation across `genotoxicity_class`, drawing only rows whose product
  and impurity are both already covered (frozen pool plus whatever pass 1
  committed). Ties broken towards rows that were in the previous sample, which
  minimises churn.

PASS 3 -- relaxed fallback, only if pass 2 cannot reach n_samples.

Cost (new molecules needing rejection + solubility predictions):

    FDA   :   5  (  1 product +   4 genotoxins), 60/60  exact genotoxins
    USPTO : 341  (154 products + 187 genotoxins), 305/305 exact genotoxins

The 154 new USPTO products are a hard floor: those genotoxins pair with no
already-predicted product anywhere in the new pool.
'''

import hashlib
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import PandasTools
from rdkit.DataStructs.cDataStructs import ExplicitBitVect
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


# =====================================================================
# PATHS AND SETTINGS
# =====================================================================

SAMPLES_FOLDER = Path("data/appdata/samples")
UNIQUE_FOLDER = SAMPLES_FOLDER / "unique_solutes"

PREDICTED_FROZEN_FILE = SAMPLES_FOLDER / "predicted_solutes_frozen.csv"
PREVIOUS_PAIRS_FROZEN_FILE = SAMPLES_FOLDER / "genotoxic_previous_pairs_frozen.csv"
NEW_MOLECULES_FILE = SAMPLES_FOLDER / "genotoxic_new_molecules.csv"

N_SAMPLES = 3000

# Rows kept per exact-match genotoxin in pass 1. 1 gives full coverage at
# minimum cost; raising it buys more exact rows at ~130 extra molecules each.
COVER_PER_GENOTOXIN = 1

PRODUCT_COL = "product_smiles"
IMPURITY_COL = "impurity_smiles"

# Datasets whose unique-solute lists form the global prediction pool.
ALL_DATASETS = [
    "fda", "fda_i", "surfs", "pollutants", "pigs", "coconut",
    "genotoxic", "ppps", "catalyst", "uspto_p", "uspto_r", "uspto_i", "retro",
]

# (source pool, dataset1, dataset2)
GENOTOXIC_CASES = [
    (
        Path("data/appdata/matching_genotoxic/fda_genotoxic_samples.csv"),
        "fda",
        "genotoxic",
    ),
    (
        Path("data/appdata/matching_genotoxic/uspto_genotoxic_samples.csv"),
        "uspto_p",
        "genotoxic",
    ),
]


# =====================================================================
# FINGERPRINTS AND SIMILARITY
# =====================================================================
# Kept byte-identical in behaviour to appdata_sampler.py so that the
# `similarity` column stays comparable across all sample files.

class MorganFP:
    def __init__(self, fp, names):
        self.fp = fp
        self.names = names

    def __len__(self):
        return len(self.fp)


def get_cfps(mol, radius=2, nBits=1024, counts=False, dtype=None):
    """Morgan fingerprint of a molecule. Feature utilization not implemented."""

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
        includeRingMembership=True,
    )

    DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)

    return MorganFP(arr, range(nBits))


def np_to_rdkit_fp(np_arr):
    fp = ExplicitBitVect(len(np_arr))

    for i, bit in enumerate(np_arr):
        if bit:
            fp.SetBit(i)

    return fp


def calculate_similarities(df, product_col, impurity_col):
    """Product-impurity Tanimoto similarities, fingerprinting unique SMILES only."""

    unique_smiles = pd.unique(
        pd.concat(
            [df[product_col], df[impurity_col]],
            ignore_index=True,
        ).dropna()
    )

    fp_df = pd.DataFrame(unique_smiles, columns=["smiles"])

    PandasTools.AddMoleculeColumnToFrame(
        fp_df,
        smilesCol="smiles",
        molCol="mol",
    )

    fp_df["FP"] = fp_df["mol"].map(get_cfps)

    fp_lookup = dict(zip(fp_df["smiles"], fp_df["FP"]))

    similarities = []

    for product, impurity in zip(df[product_col], df[impurity_col]):

        fp1 = fp_lookup.get(product)
        fp2 = fp_lookup.get(impurity)

        if fp1 is None or fp2 is None:
            similarities.append(np.nan)
            continue

        similarities.append(
            DataStructs.TanimotoSimilarity(
                np_to_rdkit_fp(fp1.fp),
                np_to_rdkit_fp(fp2.fp),
            )
        )

    return similarities


# =====================================================================
# DETERMINISTIC HASHING
# =====================================================================

def stable_hash(*parts):
    """
    Order-independent, run-independent rank key.

    Depends only on the content handed to it, so a row keeps its rank no matter
    what else is added to or removed from the pool. This is what makes the
    re-sample stable against the false-positive cleanup.
    """

    payload = "||".join(str(p) for p in parts).encode("utf-8")

    return int(hashlib.blake2b(payload, digest_size=8).hexdigest(), 16)


# =====================================================================
# FROZEN PREDICTION POOL
# =====================================================================

def load_frozen_predicted_pool():
    """
    Return the set of SMILES that already have predictions.

    Snapshotted on first use. Later runs read the snapshot, so re-running this
    script is idempotent even though it rewrites `unique_solutes/`.
    """

    if PREDICTED_FROZEN_FILE.exists():

        pool = set(
            pd.read_csv(PREDICTED_FROZEN_FILE)["solute_smiles"].dropna()
        )

        print(
            f"Frozen prediction pool: {len(pool):,} SMILES "
            f"(from {PREDICTED_FROZEN_FILE})"
        )

        return pool

    pool = set()

    for dataset in ALL_DATASETS:

        path = UNIQUE_FOLDER / f"{dataset}_unique_solutes.csv"

        if not path.exists():
            raise FileNotFoundError(
                f"Cannot build the frozen pool: {path} is missing. "
                f"Run appdata_sampler.py first."
            )

        pool |= set(pd.read_csv(path)["input_solute"].dropna())

    PREDICTED_FROZEN_FILE.parent.mkdir(parents=True, exist_ok=True)

    pd.Series(sorted(pool), name="solute_smiles").to_csv(
        PREDICTED_FROZEN_FILE,
        index=False,
    )

    print(
        f"Frozen prediction pool: {len(pool):,} SMILES "
        f"(snapshotted to {PREDICTED_FROZEN_FILE})"
    )

    return pool


def load_frozen_previous_pairs(dataset1):
    """
    Return the (product, impurity) pairs of the ORIGINAL sample for `dataset1`.

    Snapshotted on first use for the same reason as the prediction pool: this
    script overwrites the very sample files the churn tie-breaker reads from, so
    reading them live would make the second run disagree with the first. The
    snapshot pins the tie-breaker to the pre-cleanup sample forever.
    """

    if PREVIOUS_PAIRS_FROZEN_FILE.exists():

        frozen = pd.read_csv(PREVIOUS_PAIRS_FROZEN_FILE)

        frozen = frozen[frozen["dataset"] == dataset1]

        return set(
            zip(
                frozen[PRODUCT_COL].astype(str),
                frozen[IMPURITY_COL].astype(str),
            )
        )

    # First run: snapshot every genotoxic case at once, before any is rewritten.
    records = []

    for _, other_dataset1, _ in GENOTOXIC_CASES:

        path = SAMPLES_FOLDER / f"{other_dataset1}_genotoxic_samples.csv"

        if not path.exists():
            continue

        previous = pd.read_csv(path)

        records.append(
            pd.DataFrame({
                "dataset": other_dataset1,
                PRODUCT_COL: previous[PRODUCT_COL].astype(str),
                IMPURITY_COL: previous[IMPURITY_COL].astype(str),
            })
        )

    if records:
        snapshot = pd.concat(records, ignore_index=True).drop_duplicates()
    else:
        snapshot = pd.DataFrame(
            columns=["dataset", PRODUCT_COL, IMPURITY_COL]
        )

    PREVIOUS_PAIRS_FROZEN_FILE.parent.mkdir(parents=True, exist_ok=True)

    snapshot.to_csv(PREVIOUS_PAIRS_FROZEN_FILE, index=False)

    print(
        f"Frozen previous-sample pairs: {len(snapshot):,} "
        f"(snapshotted to {PREVIOUS_PAIRS_FROZEN_FILE})"
    )

    subset = snapshot[snapshot["dataset"] == dataset1]

    return set(
        zip(subset[PRODUCT_COL], subset[IMPURITY_COL])
    )


# =====================================================================
# CANDIDATE ANNOTATION
# =====================================================================

def annotate_pool(pool_file, dataset1, predicted):
    """
    Load a genotoxic pool and annotate each row with its selection metadata.

    Adds:
        _exact  -- row was an exact curated-genotoxin match
        _pnew   -- product needs a new prediction
        _inew   -- impurity needs a new prediction
        _prev   -- pair was in the previous sample (churn minimisation)
        _hash   -- content-addressed rank key
    """

    df = pd.read_csv(pool_file)

    missing = [
        col for col in (PRODUCT_COL, IMPURITY_COL, "genotoxicity_class", "match_basis")
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns in {pool_file}: {missing}")

    df = df[df[PRODUCT_COL].notna() & df[IMPURITY_COL].notna()]
    df = df.reset_index(drop=True)

    previous_pairs = load_frozen_previous_pairs(dataset1)

    products = df[PRODUCT_COL].astype(str)
    impurities = df[IMPURITY_COL].astype(str)

    df["_exact"] = df["match_basis"].astype(str).str.contains("exact")
    df["_pnew"] = ~df[PRODUCT_COL].isin(predicted)
    df["_inew"] = ~df[IMPURITY_COL].isin(predicted)

    df["_prev"] = [
        (p, i) in previous_pairs
        for p, i in zip(products, impurities)
    ]

    # Hash the whole source record, not just the pair: the pools legitimately
    # contain the same (product, impurity) via different reaction routes, and
    # hashing only the pair would tie them and let their relative order depend
    # on where they happen to sit in the file.
    source_columns = [
        col for col in df.columns if not col.startswith("_")
    ]

    df["_hash"] = [
        stable_hash(*record)
        for record in df[source_columns].astype(str).itertuples(
            index=False,
            name=None,
        )
    ]

    df["genotoxicity_class"] = df["genotoxicity_class"].astype(str)

    print(
        f"  pool rows: {len(df):,} | "
        f"exact rows: {df['_exact'].sum():,} | "
        f"distinct exact genotoxins: {df.loc[df['_exact'], IMPURITY_COL].nunique():,} | "
        f"classes: {df['genotoxicity_class'].nunique()}"
    )

    return df, len(previous_pairs)


# =====================================================================
# PASS 1 -- EXACT-MATCH GENOTOXIN COVERAGE
# =====================================================================

def cover_exact_genotoxins(df, covered, per_genotoxin):
    """
    Guarantee every exact-match genotoxin is represented, as cheaply as possible.

    Groups are visited cheapest-first (those reachable via an already-covered
    product go first, so their products are banked before the expensive ones are
    considered). Within a group, candidate rows are ordered by:
        1. product already covered
        2. pair was in the previous sample
        3. content hash
    """

    exact = df[df["_exact"]]

    if exact.empty:
        return [], covered

    groups = list(exact.groupby(IMPURITY_COL, sort=False))

    # Deterministic, cheapest-first group order.
    groups.sort(
        key=lambda kv: (
            bool(kv[1]["_pnew"].all()),
            stable_hash(kv[0]),
        )
    )

    chosen = []

    for genotoxin, group in groups:

        ranked = group.assign(
            _rank=list(
                zip(
                    group["_pnew"],
                    ~group["_prev"],
                    group["_hash"],
                )
            )
        ).sort_values("_rank")

        for idx in ranked.index[:per_genotoxin]:

            row = df.loc[idx]

            covered.add(row[PRODUCT_COL])
            covered.add(row[IMPURITY_COL])

            chosen.append(idx)

    print(
        f"  pass 1: {len(chosen):,} rows covering "
        f"{exact[IMPURITY_COL].nunique():,} exact genotoxins"
    )

    return chosen, covered


# =====================================================================
# PASS 2/3 -- CLASS-BALANCED FILL
# =====================================================================

def tier(row):
    """Lower is cheaper / more desirable."""

    if row["_exact"] and not row["_pnew"] and not row["_inew"]:
        return 0
    if row["_exact"] and not row["_pnew"]:
        return 1
    if not row["_exact"] and not row["_pnew"] and not row["_inew"]:
        return 2
    if not row["_exact"] and not row["_pnew"]:
        return 3
    if row["_exact"]:
        return 4

    return 5


def balanced_fill(candidates, n_wanted):
    """
    Equal allocation across `genotoxicity_class`, capacity aware.

    Replaces the original `rng.permutation` round-robin with a deterministic
    one: classes are visited in order of (current allocation, class name), so
    the result depends only on the candidate set.
    """

    if n_wanted <= 0 or candidates.empty:
        return []

    candidates = candidates.assign(
        _tier=candidates.apply(tier, axis=1),
    )

    candidates = candidates.assign(
        _rank=list(
            zip(
                candidates["_tier"],
                ~candidates["_prev"],
                candidates["_hash"],
            )
        )
    )

    classes = sorted(candidates["genotoxicity_class"].unique())

    order = {
        cls: candidates[candidates["genotoxicity_class"] == cls]
        .sort_values("_rank")
        .index.tolist()
        for cls in classes
    }

    pointer = {cls: 0 for cls in classes}
    allocated = {cls: 0 for cls in classes}

    chosen = []
    remaining = n_wanted

    while remaining > 0:

        active = [cls for cls in classes if pointer[cls] < len(order[cls])]

        if not active:
            break

        for cls in sorted(active, key=lambda c: (allocated[c], c)):

            if remaining == 0:
                break

            if pointer[cls] >= len(order[cls]):
                continue

            chosen.append(order[cls][pointer[cls]])

            pointer[cls] += 1
            allocated[cls] += 1
            remaining -= 1

    return chosen


# =====================================================================
# SAMPLING ONE CASE
# =====================================================================

def sample_case(pool_file, dataset1, dataset2, predicted):

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset1} - {dataset2}")
    print("=" * 65)

    df, n_previous = annotate_pool(pool_file, dataset1, predicted)

    covered = set(predicted)

    # --- pass 1: exact-match coverage -------------------------------

    chosen, covered = cover_exact_genotoxins(
        df,
        covered,
        COVER_PER_GENOTOXIN,
    )

    # --- pass 2: class-balanced fill from zero-cost rows -------------
    # `covered` is final here: pass 2 only takes rows that cost nothing, so it
    # cannot widen the set. That lets us pre-filter instead of re-checking.

    remaining = df.drop(index=chosen)

    free = remaining[
        remaining[PRODUCT_COL].isin(covered)
        & remaining[IMPURITY_COL].isin(covered)
    ]

    fill = balanced_fill(free, N_SAMPLES - len(chosen))

    chosen.extend(fill)

    print(f"  pass 2: {len(fill):,} zero-cost rows (pool of {len(free):,})")

    # --- pass 3: relaxed fallback ------------------------------------

    if len(chosen) < N_SAMPLES:

        leftover = df.drop(index=chosen)

        extra = balanced_fill(leftover, N_SAMPLES - len(chosen))

        chosen.extend(extra)

        for idx in extra:
            covered.add(df.loc[idx, PRODUCT_COL])
            covered.add(df.loc[idx, IMPURITY_COL])

        print(f"  pass 3: {len(extra):,} relaxed rows (zero-cost pool exhausted)")

    sampled = df.loc[chosen].copy()

    # Deterministic shuffle so the file order carries no selection signal.
    sampled = sampled.sort_values("_hash").reset_index(drop=True)

    # --- report -------------------------------------------------------

    new_products = sorted(set(sampled.loc[sampled["_pnew"], PRODUCT_COL]))
    new_impurities = sorted(set(sampled.loc[sampled["_inew"], IMPURITY_COL]))

    exact_total = df.loc[df["_exact"], IMPURITY_COL].nunique()
    exact_covered = sampled.loc[sampled["_exact"], IMPURITY_COL].nunique()

    print(
        f"\n  rows: {len(sampled):,} | "
        f"classes: {sampled['genotoxicity_class'].nunique()}/{df['genotoxicity_class'].nunique()}"
    )
    print(
        f"  exact genotoxins covered: {exact_covered}/{exact_total} "
        f"({sampled['_exact'].sum():,} exact rows)"
    )
    print(
        f"  previous rows reused: {sampled['_prev'].sum():,}/{n_previous:,}"
    )
    print(
        f"  NEW molecules to predict: {len(new_products) + len(new_impurities):,} "
        f"({len(new_products):,} {dataset1} products + "
        f"{len(new_impurities):,} genotoxins)"
    )

    # --- similarity and output ---------------------------------------

    sampled["similarity"] = calculate_similarities(
        sampled,
        PRODUCT_COL,
        IMPURITY_COL,
    )

    sampled[f"input_solute_{dataset1}"] = sampled[PRODUCT_COL]
    sampled[f"input_solute_{dataset2}"] = sampled[IMPURITY_COL]

    output = sampled.drop(
        columns=["_exact", "_pnew", "_inew", "_prev", "_hash"]
    )

    output_file = SAMPLES_FOLDER / f"{dataset1}_{dataset2}_samples.csv"

    output.to_csv(output_file, index=False)

    print(f"  saved: {output_file}")
    print(
        f"  missing similarities: {output['similarity'].isna().sum():,}"
    )

    new_molecules = [
        {"solute_smiles": s, "dataset": dataset1, "role": "product"}
        for s in new_products
    ] + [
        {"solute_smiles": s, "dataset": dataset2, "role": "impurity"}
        for s in new_impurities
    ]

    return new_molecules


# =====================================================================
# POST-PROCESSING
# =====================================================================
# Mirrors the tail of appdata_sampler.py. Both steps are pure functions of the
# sample CSVs on disk, so re-running them here reproduces exactly what the full
# sampler would produce, without touching the other sample files.

def post_process():

    print("\n" + "=" * 65)
    print("POST-PROCESSING")
    print("=" * 65)

    similarity_files = glob(str(SAMPLES_FOLDER / "*_samples.csv"))

    threshold_data = []

    for file in similarity_files:

        df = pd.read_csv(file)

        threshold_data.append({
            "combination": Path(file).stem.replace("_samples", ""),
            "low_threshold": df["similarity"].quantile(0.33),
            "high_threshold": df["similarity"].quantile(0.66),
        })

    threshold_df = pd.DataFrame(threshold_data)

    output_summary_file = SAMPLES_FOLDER / "similarity_thresholds_33_66.csv"

    threshold_df.to_csv(output_summary_file, index=False)

    print(f"Saved similarity thresholds to {output_summary_file}")

    UNIQUE_FOLDER.mkdir(exist_ok=True)

    for dset in ALL_DATASETS:

        unique_solutes = set()

        for file in similarity_files:

            if dset not in Path(file).stem:
                continue

            df = pd.read_csv(file)

            column_name = f"input_solute_{dset}"

            if column_name in df.columns:
                unique_solutes.update(df[column_name].dropna().unique())

        if unique_solutes:

            out_path = UNIQUE_FOLDER / f"{dset}_unique_solutes.csv"

            pd.Series(
                sorted(unique_solutes),
                name="input_solute",
            ).to_csv(out_path, index=False)

    print(f"Rewrote unique solute lists in {UNIQUE_FOLDER}")


# =====================================================================
# REJECTION AND SOLUBILITY INPUTS
# =====================================================================
# Mirrors appdata_rejection_input_processing.py and
# appdata_process_solubility_inputs.py (also appended to appdata_sampler.py).
#
# Written twice:
#   * the FULL input, byte-compatible with what appdata_sampler.py produces,
#     so downstream steps are unchanged;
#   * a DELTA input covering only the molecules this re-sample newly introduced,
#     so the 343 new predictions can be run on their own instead of redoing all
#     ~25.7k solutes. Merge the delta outputs back into the full prediction set.

REJECTION_INPUT_FOLDER = Path("data/appdata/rejection/input")
REJECTION_DELTA_FOLDER = Path("data/appdata/rejection/input_new")
SOLUBILITY_INPUT_FOLDER = Path("data/appdata/solubility/input")
SOLUBILITY_DELTA_FOLDER = Path("data/appdata/solubility/input_new")

SOLVENTS = [
    "Acetone", "Acetonitrile", "Ethanol", "Methanol",
    "Dimethyl formamide", "Ethyl acetate",
    "Methyl tetrahydrofuran", "Toluene", "Water",
]

SOLVENT_SPELLING = {
    "Water": "Water",
    "Acetone": "Acetone",
    "Acetonitrile": "Acetonitrile",
    "Ethanol": "Ethanol",
    "Methanol": "Methanol",
    "Dimethyl formamide": "Dimethylformamide",
    "Ethyl acetate": "Ethyl acetate",
    "Methyl tetrahydrofuran": "2-Methyltetrahydrofuran",
    "Toluene": "Toluene",
}

PRESSURE = 30
TEMPERATURE = 20
PROCESS_CONFIGURATION = "CF"


def collect_all_unique_solutes():
    """Deduplicated union of every per-dataset unique-solute list."""

    frames = [
        pd.read_csv(UNIQUE_FOLDER / f"{dataset}_unique_solutes.csv")
        for dataset in ALL_DATASETS
    ]

    big_df = pd.concat(frames, ignore_index=True).drop_duplicates()

    return big_df["input_solute"].dropna().tolist()


def write_rejection_inputs(solutes, out_folder):
    """One input file per solvent, covering every membrane valid for it."""

    out_folder.mkdir(parents=True, exist_ok=True)

    perm_df = pd.read_csv("data/appdata/permeance_data.csv", index_col=0)

    total = 0

    for solvent in SOLVENTS:

        spelling = SOLVENT_SPELLING[solvent]

        valid_membranes = perm_df[perm_df[spelling].notna()].index.tolist()

        records = []

        for membrane in valid_membranes:

            permeance = perm_df.loc[membrane, spelling]

            for smiles in solutes:
                records.append({
                    "membrane": membrane,
                    "solvent": spelling,
                    "solute_smiles": smiles,
                    "secondary_solute_smiles": smiles,
                    "secondary_solute_ratio": 0.5,
                    "pressure": PRESSURE,
                    "temperature": TEMPERATURE,
                    "process_configuration": PROCESS_CONFIGURATION,
                    "permeance": permeance,
                })

        records_df = pd.DataFrame(records)

        # Index retained to match appdata_rejection_input_processing.py.
        records_df.to_csv(out_folder / f"{solvent}_input.csv")

        total += len(records_df)

    print(
        f"  rejection inputs: {len(solutes):,} solutes -> "
        f"{total:,} rows across {len(SOLVENTS)} files in {out_folder}"
    )


def write_solubility_input(solutes, out_file):
    """Single deduplicated solute list for the solubility predictor."""

    out_file.parent.mkdir(parents=True, exist_ok=True)

    unique_smiles = sorted(set(solutes))

    pd.DataFrame({"solute_smiles": unique_smiles}).to_csv(
        out_file,
        index=False,
    )

    print(f"  solubility input: {len(unique_smiles):,} solutes -> {out_file}")


def write_prediction_inputs(new_molecules):

    print("\n" + "=" * 65)
    print("REJECTION AND SOLUBILITY INPUTS")
    print("=" * 65)

    all_solutes = collect_all_unique_solutes()

    print(f"\nFULL input set ({len(all_solutes):,} solutes)")

    write_rejection_inputs(all_solutes, REJECTION_INPUT_FOLDER)

    write_solubility_input(
        all_solutes,
        SOLUBILITY_INPUT_FOLDER / "all_unique_smiles.csv",
    )

    # ----------------------------------------------------------------
    # Delta: only what this re-sample added.
    # ----------------------------------------------------------------

    delta = [s for s in new_molecules if s in set(all_solutes)]

    print(f"\nDELTA input set ({len(delta):,} newly introduced solutes)")

    write_rejection_inputs(delta, REJECTION_DELTA_FOLDER)

    write_solubility_input(
        delta,
        SOLUBILITY_DELTA_FOLDER / "new_unique_smiles.csv",
    )


# =====================================================================
# MAIN
# =====================================================================

def main():

    predicted = load_frozen_predicted_pool()

    new_molecules = []

    for pool_file, dataset1, dataset2 in GENOTOXIC_CASES:
        new_molecules.extend(
            sample_case(pool_file, dataset1, dataset2, predicted)
        )

    new_df = pd.DataFrame(new_molecules).drop_duplicates(
        subset="solute_smiles"
    )

    new_df.to_csv(NEW_MOLECULES_FILE, index=False)

    post_process()

    write_prediction_inputs(new_df["solute_smiles"].tolist())

    print("\n" + "=" * 65)
    print("GENOTOXIC RE-SAMPLING COMPLETE")
    print("=" * 65)
    print(
        f"\nMolecules needing new rejection + solubility predictions: "
        f"{len(new_df):,}"
    )
    print(f"Listed in: {NEW_MOLECULES_FILE}")
    print(
        f"Predict those from {REJECTION_DELTA_FOLDER} and "
        f"{SOLUBILITY_DELTA_FOLDER / 'new_unique_smiles.csv'}, "
        f"then merge into the full result set."
    )


if __name__ == "__main__":
    main()
