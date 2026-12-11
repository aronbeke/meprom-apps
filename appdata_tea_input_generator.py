"""
Generate techno-economic analysis (TEA) input tables for appdata
product-impurity pairs.

For every (sample pair, solvent) combination the script
  1. selects two membranes from the rejection ensembles:
     - best_membrane_ternary: the most selective one (solute 2 vs. solute 1), used for the
       ternary separation (also written as 'membrane' for backwards compatibility),
     - best_membrane_binary: the one with the highest rejection of the main solute (solute 1),
       which can be used for the concentration after the ternary separation,
  2. draws N_SAMPLES samples of rejection and solubility,
  3. writes one record per sample (all original sample columns are kept).

Rejection uncertainty (REJECTION_UNCERTAINTY / --rejection-uncertainty):
  binned (default): the ensemble mean of the 5 CV-fold models is the prediction; the true rejection is sampled from
      N(prediction, sigma) truncated at REJECTION_R_MAX, sigma = held-out NF10K error of the model in the
      predicted-rejection bin (MAE * sqrt(pi/2), REJECTION_SIGMA; appdata_rejection_error_model.py); the errors of the two solutes on the same membrane
      are correlated with REJECTION_RHO (--rho), those of the same solute on different membranes with
      REJECTION_RHO_MEMBRANES (--rho-membranes; default: NF10K estimate) (RejectionErrorModel).
      Used for the replicates and the membrane selection Monte Carlo.
  ensemble: Gaussian fitted to the 5 fold predictions, clipped at R = 1, independent draws (previous method).
The membrane is selected on the ensemble-mean selectivity with both methods.

Pairs with missing / NaN rejection or solubility predictions, or with a solute
containing elements outside SolProp's domain (SOLPROP_ELEMENTS), are skipped
and not written to the output. Sampled solubilities in the solvent are capped at
the pure-solute concentration.

Extractor solubility: solubility in the solvent x partition coefficient K (solvent -> extractor),
with K from the SolProp solvation free energies, log10 K = (dGsolv,solvent - dGsolv,extractor) / (RT ln10)
(molar standard state, so solid-state terms cancel). K is sampled with the dGsolv uncertainties only, so
the solubility uncertainty (dominated by the solid-state part, common to both solvents) no longer enters
the partition coefficient. The extractor solubility is not capped: the TEA only uses its ratio to the
solubility in the solvent (logPhi = log10 K).

Usage: python appdata_tea_input_generator.py <dset1> <dset2> [--rejection-uncertainty residual|ensemble]
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.special
import rdkit.Chem
import rdkit.Chem.AllChem

import model.energetics

# ----------------------------------------------------------------------
# Constants (SI units unless stated otherwise)
# ----------------------------------------------------------------------

T = 293                          # K
DP = 30e5                        # Pa (30 bar)
KB = 1.380649e-23                # J/K
NA = 6.02214076e23               # 1/mol
STANDARD_SOLUTE_DENSITY = 1300   # kg/m3

N_SAMPLES = 5
N_MC_MEMBRANE = 10000
SEED = 42

# Rejection uncertainty (command line: --rejection-uncertainty, --rho, --rho-membranes)
#   'binned':   ensemble mean = prediction; true rejection ~ N(prediction, sigma), sigma = held-out NF10K RMSE of the
#               model in the predicted-rejection bin (REJECTION_SIGMA), truncated at REJECTION_R_MAX; the two solutes on the same
#               membrane correlated with REJECTION_RHO, the same solute on different membranes with
#               REJECTION_RHO_MEMBRANES. sigma from appdata_rejection_error_model.py.
#   'ensemble': Gaussian fitted to the 5 CV-fold predictions, clipped at R = 1, independent draws (previous method)
REJECTION_UNCERTAINTY = 'binned'
REJECTION_ERROR_MODEL_PATH = 'data/appdata/rejection_error_model/mcmpnn_v103_error_model.json'
REJECTION_SIGMA = 'mae'  # 'mae': sigma = MAE * sqrt(pi/2) per bin (default; calibrated, see the error-model script); 'rmse'
REJECTION_RHO = 0.5      # error correlation of solute 1 and 2 on the same membrane (assumption, see RejectionErrorModel)
REJECTION_RHO_MEMBRANES = None  # same solute on different membranes; None: NF10K estimate of the error model (0.06)
REJECTION_R_MAX = 0.999  # upper truncation of the sampled rejections

# Membrane selection for the ternary separation (command line: --membrane-selection, --cratio-0, --cratio-target)
#   'recovery':    highest product recovery (main solute, solute 1) of the ternary NF separation at the target purity,
#                  from the TEA's own NF cascade model (model.energetics), tabulated once per concentration ratio
#                  (NF recovery table, see build_nf_recovery_table); ties (e.g. NF infeasible on all membranes)
#                  broken by selectivity
#   'selectivity': highest selectivity (1 - R2) / (1 - R1) (previous method)
MEMBRANE_SELECTION = 'recovery'
CRATIO_0 = 10        # feed ratio main solute / impurity (as appdata_tea.py --cratio-0)
CRATIO_TARGET = 100  # target ratio (as appdata_tea.py --cratio-target)
NF_RECOVERY_TABLE_DIR = 'results_appdata/membrane_selection/'
# Table axes: x = -log10(1 - R) of solute 1 and 2 (R from -0.58 to 0.999), log10 of the solute diffusivity [m2/s]
# (appdata range -9.6 to -8.4); solvent-specific: solvent properties, median solvent permeance of its membranes
NF_RECOVERY_GRID_X = np.round(np.linspace(-0.2, 3.0, 25), 6)
NF_RECOVERY_GRID_LOG_D = np.array([-9.6, -9.3, -9.0, -8.7, -8.4])
NF_RECOVERY_REFERENCE = {'molar_volume': 3e-4,   # m3/mol (recovery insensitive)
                         'solubility': 1e3,      # mol/m3, not limiting (feed: 10 mol/m3 main solute, as in the TEA)
                         'mw': 0.3,              # kg/mol (not used by the NF model)
                         'max_reference_concentration': 10}  # mol/m3, as ternary_separation_set

# Diffusivity / radius estimation
RADIUS_MIN_ANGSTROM = 1.0        # radii outside this range are treated as unrealistic
RADIUS_MAX_ANGSTROM = 50.0
FALLBACK_DIFFUSIVITY = 1e-9      # m2/s, used when no realistic radius is available
MAX_HEAVY_ATOMS_3D = 50          # larger solutes skip 3D embedding -> molar-volume radius
EMBED_SEED = 0xf00d
EMBED_TIMEOUT_S = 30             # per embedding attempt (used if RDKit supports it)
RADIUS_CACHE_PATH = 'data/appdata/cache/solute_radius_cache.csv'
RADIUS_CACHE_SAVE_EVERY = 100

# Rejection ensemble columns
REJECTION_COLUMNS = [
    f"rejection_mcmpnn_v103_fold{i}"
    for i in range(5)
]

# SolProp columns
LOGS_COL = "logS298 [log10(mol/L)]"
LOGS_UNCERTAINTY_COL = "uncertainty logS298 [log10(mol/L)]"
DGSOLV_COL = "dGsolv298 [kcal/mol]"
DGSOLV_UNCERTAINTY_COL = "uncertainty dGsolv298 [kcal/mol]"
RT_LN10_298 = 1.987204e-3 * 298.15 * np.log(10)  # kcal/mol, converts dGsolv298 differences to log10 K

# Elements SolProp is valid for; pairs with any other element in a solute are skipped
SOLPROP_ELEMENTS = frozenset({'H', 'B', 'C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I'})

SOLVENTS = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide',
            'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']

# SMILES used in the SolProp output file names
SOLUBILITY_FILE_SMILES = {
    'Acetone': 'CC(C)=O',
    'Acetonitrile': 'N#CC',
    'Ethanol': 'CCO',
    'Methanol': 'CO',
    'Dimethyl formamide': 'O=CN(C)C',
    'Ethyl acetate': 'CC(OCC)=O',
    'Methyl tetrahydrofuran': 'CC1CCCO1',
    'Toluene': 'CC1=CC=CC=C1',
    'Water': 'O',
    'Heptane': 'CCCCCCC',
}

# Prediction outputs are split across several files (e.g. a full run plus the
# delta runs produced by appdata_sampler_genotoxic.py), so both directories are
# scanned and every matching file is concatenated rather than one fixed path
# being read. Duplicate records are dropped by build_rejection_lookup /
# build_solubility_lookup (keep='first'), so overlapping files are harmless.
REJECTION_OUTPUT_DIR = 'data/appdata/rejection/output'
SOLUBILITY_OUTPUT_DIR = 'data/appdata/solubility/output'

# Column names of the solvents in permeance_data.csv
SOLVENT_SPELLING = {
    'Water': 'Water',
    'Acetone': 'Acetone',
    'Acetonitrile': 'Acetonitrile',
    'Ethanol': 'Ethanol',
    'Methanol': 'Methanol',
    'Dimethyl formamide': 'Dimethylformamide',
    'Ethyl acetate': 'Ethyl acetate',
    'Methyl tetrahydrofuran': '2-Methyltetrahydrofuran',
    'Toluene': 'Toluene',
}


# ----------------------------------------------------------------------
# Similarity classification
# ----------------------------------------------------------------------

def get_similarity_thresholds(cat_df, dset1, dset2):
    for combination in (f"{dset1}_{dset2}", f"{dset2}_{dset1}"):
        match = cat_df[cat_df["combination"] == combination]
        if not match.empty:
            return (float(match.iloc[0]["low_threshold"]),
                    float(match.iloc[0]["high_threshold"]))
    raise ValueError(f"No thresholds found for combination: {dset1}, {dset2}")


def classify_similarity(similarity, low_threshold, high_threshold):
    """Vectorised: returns 'low' / 'average' / 'high' (None for NaN)."""
    similarity = np.asarray(similarity, dtype=float)
    levels = np.where(similarity < low_threshold, "low",
                      np.where(similarity < high_threshold, "average", "high"))
    levels = levels.astype(object)
    levels[~np.isfinite(similarity)] = None
    return levels


# ----------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------

def sample_rejection(predictions, n_samples, rng):
    """
    Fit a Gaussian to ensemble predictions and sample from it.
    Samples are clipped to the physical interval [-inf, 1].
    """
    predictions = np.asarray(predictions, dtype=float)
    mu = predictions.mean()
    sigma = predictions.std(ddof=1) if len(predictions) > 1 else 0.0

    if sigma < 1e-12:
        return np.full(n_samples, min(mu, 1.0))

    return np.clip(rng.normal(mu, sigma, size=n_samples), -np.inf, 1)


class RejectionErrorModel:
    """
    Binned prediction error of the rejection model (sigma per predicted-rejection bin from the errors on held-out
    NF10K records: 'mae' = MAE * sqrt(pi/2) or 'rmse'; see appdata_rejection_error_model.py).

    The true rejection of a solute is sampled from a normal distribution around the ensemble-mean prediction,
    N(R_pred, sigma(R_pred)), truncated at r_max (the true rejection cannot exceed 1; no pile-up at R = 1).
    Error correlations (Gaussian copula: correlated standard normals z mapped to the truncated marginals by the
    inverse CDF), from a factor model z[s, m] = sqrt(rho_m) a[s] + sqrt(rho) b[m] + sqrt(1 - rho - rho_m) e[s, m]:
        rho    two solutes on the same membrane: batch-to-batch / operating variation shifts the rejections of all
               solutes together (not identifiable from NF10K: assumption)
        rho_m  the same solute on different membranes: solute-specific model error (NF10K estimate stored in the
               error model, used when rho_m is None)
        0      different solutes on different membranes
    """

    def __init__(self, path=REJECTION_ERROR_MODEL_PATH, rho=REJECTION_RHO, rho_m=REJECTION_RHO_MEMBRANES,
                 r_max=REJECTION_R_MAX, sigma=REJECTION_SIGMA):
        with open(path) as f:
            meta = json.load(f)
        self.edges = np.asarray(meta['bin_edges'], dtype=float)
        self.sigma_metric = sigma
        self.sigmas = np.asarray(meta[f'sigma_{sigma}'], dtype=float)
        assert len(self.sigmas) == len(self.edges) + 1
        if rho_m is None:
            rho_m = round(meta['rho_membranes_estimate']['value'], 3)
        if not (rho >= 0 and rho_m >= 0 and rho + rho_m < 1):
            raise ValueError(f'need rho >= 0, rho_m >= 0 and rho + rho_m < 1 (rho={rho}, rho_m={rho_m})')
        self.rho = float(rho)
        self.rho_m = float(rho_m)
        self.r_max = float(r_max)
        self.label = meta['model_label']

    def __repr__(self):
        return (f"RejectionErrorModel({self.label}, bins={self.edges.tolist()}, sigma_{self.sigma_metric}={self.sigmas.round(3).tolist()}, "
                f"rho={self.rho}, rho_m={self.rho_m}, r_max={self.r_max})")

    def sigma(self, prediction):
        return float(self.sigmas[np.searchsorted(self.edges, prediction, side='left')])

    def pair_normals(self, n, rng, n_membranes=1):
        """Standard normals z[n, solute (1, 2), membrane] with the correlation structure above."""
        solute_factor = rng.standard_normal((n, 2, 1))
        membrane_factor = rng.standard_normal((n, 1, n_membranes))
        own = rng.standard_normal((n, 2, n_membranes))
        return (np.sqrt(self.rho_m) * solute_factor + np.sqrt(self.rho) * membrane_factor
                + np.sqrt(1 - self.rho - self.rho_m) * own)

    def transform(self, prediction, z):
        """Rejection samples (truncated normal at r_max) for the ensemble-mean prediction and standard normals z."""
        sigma = self.sigma(prediction)
        upper = scipy.special.ndtr((self.r_max - prediction) / sigma)
        return prediction + sigma * scipy.special.ndtri(scipy.special.ndtr(z) * upper)


def sample_solubility(logS, uncertainty, n_samples, rng, max_concentration=np.inf):
    """
    Sample SolProp log10(solubility [mol/L]) predictions.
    Returns solubility samples in mol/m3, capped at max_concentration [mol/m3]
    (the pure-solute concentration: a solution cannot be more concentrated).
    """
    sampled_logS = rng.normal(loc=logS, scale=uncertainty, size=n_samples)
    return np.minimum(1000 * np.power(10.0, sampled_logS), max_concentration)  # mol/L -> mol/m3


def sample_log_partition(dg_solvent, dg_extractor, n_samples, rng):
    """
    Sample log10 K, K = c_extractor / c_solvent at infinite dilution, from SolProp dGsolv298 predictions
    (kcal/mol, each a (value, uncertainty) tuple; independent errors).
    """
    mu = (dg_solvent[0] - dg_extractor[0]) / RT_LN10_298
    sigma = np.hypot(dg_solvent[1], dg_extractor[1]) / RT_LN10_298
    return rng.normal(mu, sigma, size=n_samples)


def pure_solute_concentration(props):
    """Molar concentration of the pure solute [mol/m3] (density / molar mass)."""
    return 1 / props['molar_volume']


def is_solprop_eligible(smiles):
    """True if every atom of the solute is an element SolProp can predict for."""
    mol = rdkit.Chem.MolFromSmiles(smiles)
    return mol is not None and all(atom.GetSymbol() in SOLPROP_ELEMENTS for atom in mol.GetAtoms())


# ----------------------------------------------------------------------
# Solute radius / diffusivity
# ----------------------------------------------------------------------

def _embed_params(use_random_coords):
    params = rdkit.Chem.AllChem.ETKDGv3()
    params.randomSeed = EMBED_SEED
    params.useRandomCoords = use_random_coords
    if hasattr(params, 'timeout'):
        params.timeout = EMBED_TIMEOUT_S
    return params


def radius_3d_worker(smiles):
    """
    Spherical radius [Angstrom] from the 3D (vdW) molecular volume.
    Deterministic (seeded). Returns (smiles, radius or NaN, status).
    """
    try:
        mol = rdkit.Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles, np.nan, 'invalid_smiles'
        mol = rdkit.Chem.AddHs(mol)

        conf_id = rdkit.Chem.AllChem.EmbedMolecule(mol, _embed_params(False))
        if conf_id < 0:
            # random starting coordinates are more robust for large molecules
            conf_id = rdkit.Chem.AllChem.EmbedMolecule(mol, _embed_params(True))
        if conf_id < 0:
            return smiles, np.nan, 'embed_failed'

        status = 'ok'
        try:
            rdkit.Chem.AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            status = 'ok_unoptimized'

        volume = rdkit.Chem.AllChem.ComputeMolVolume(mol)  # A^3
        radius = ((3 * volume) / (4 * np.pi)) ** (1 / 3)   # A
        return smiles, float(radius), status
    except Exception as exc:
        return smiles, np.nan, f'error: {type(exc).__name__}'


def _load_radius_cache(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        return {row.smiles: (row.radius_3d_angstrom, row.status)
                for row in df.itertuples(index=False)}
    return {}


def _save_radius_cache(path, cache):
    """Merge with the on-disk cache (other jobs may write it too) and write atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    merged = _load_radius_cache(path)
    merged.update(cache)
    df = pd.DataFrame(
        [(s, r, st) for s, (r, st) in merged.items()],
        columns=['smiles', 'radius_3d_angstrom', 'status']
    )
    tmp_path = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def _small_enough_for_3d(smiles):
    mol = rdkit.Chem.MolFromSmiles(smiles)
    return mol is not None and mol.GetNumHeavyAtoms() <= MAX_HEAVY_ATOMS_3D


def get_3d_radii(smiles_list, cache_path=RADIUS_CACHE_PATH):
    """
    3D radii [Angstrom], using / extending the on-disk cache.
    Solutes above MAX_HEAVY_ATOMS_3D (or unparsable) are not embedded and get
    no entry (-> molar-volume radius downstream); they are not cached either.
    """
    small = [smi for smi in set(smiles_list) if _small_enough_for_3d(smi)]
    n_large = len(set(smiles_list)) - len(small)
    if n_large:
        print(f"{n_large} solutes above {MAX_HEAVY_ATOMS_3D} heavy atoms (or invalid): "
              f"skipping 3D embedding", flush=True)

    cache = _load_radius_cache(cache_path)
    missing = sorted(set(small) - set(cache))

    if missing:
        n_procs = int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
        print(f"Computing 3D radii for {len(missing)} solutes "
              f"({len(cache)} cached) on {n_procs} processes...", flush=True)
        with mp.Pool(n_procs) as pool:
            for i, (smi, radius, status) in enumerate(
                    pool.imap_unordered(radius_3d_worker, missing), start=1):
                cache[smi] = (radius, status)
                if i % RADIUS_CACHE_SAVE_EVERY == 0:
                    _save_radius_cache(cache_path, cache)
                    print(f"  {i}/{len(missing)} radii done", flush=True)
        _save_radius_cache(cache_path, cache)

    return {smi: cache[smi][0] for smi in small}


def _is_realistic_radius(radius_angstrom):
    return (radius_angstrom is not None
            and np.isfinite(radius_angstrom)
            and RADIUS_MIN_ANGSTROM <= radius_angstrom <= RADIUS_MAX_ANGSTROM)


def get_solute_properties(smiles_list):
    """
    Solvent-independent solute properties, computed once per unique solute.

    Radius priority:
      1. 3D vdW volume (RDKit embedding + UFF), only up to MAX_HEAVY_ATOMS_3D
      2. sphere with the molar volume MW / standard_solute_density
      3. none -> diffusivity falls back to FALLBACK_DIFFUSIVITY
    """
    unique_smiles = sorted(set(smiles_list))
    radii_3d = get_3d_radii(unique_smiles)

    props = {}
    for smi in unique_smiles:
        try:
            mw = model.energetics.molar_mass_from_smiles(smi)  # kg/mol
        except Exception:
            mw = np.nan
        if not np.isfinite(mw) or mw <= 0:
            props[smi] = None
            continue

        molar_volume = mw / STANDARD_SOLUTE_DENSITY  # m3/mol

        radius_a = radii_3d.get(smi)
        if _is_realistic_radius(radius_a):
            radius_method = '3d'
        else:
            # volume of one molecule [m3] -> sphere radius [m] -> Angstrom
            molecular_volume = molar_volume / NA
            radius_a = ((3 * molecular_volume) / (4 * np.pi)) ** (1 / 3) * 1e10
            if _is_realistic_radius(radius_a):
                radius_method = 'molar_volume'
            else:
                radius_a = np.nan
                radius_method = 'fallback_diffusivity'

        props[smi] = {
            'mw': mw,
            'molar_volume': molar_volume,
            'radius': radius_a * 1e-10,  # m (NaN if no realistic radius)
            'radius_method': radius_method,
        }
    return props


def diffusivity(radius, viscosity):
    """Stokes-Einstein-Sutherland; radius in m, viscosity in Pa s -> m2/s."""
    if not np.isfinite(radius):
        return FALLBACK_DIFFUSIVITY
    return KB * T / (6 * np.pi * viscosity * radius)


# ----------------------------------------------------------------------
# Lookup tables
# ----------------------------------------------------------------------

def _valid_solprop_rows(df):
    logs = pd.to_numeric(df[LOGS_COL], errors='coerce')
    unc = pd.to_numeric(df[LOGS_UNCERTAINTY_COL], errors='coerce')
    return df[np.isfinite(logs) & np.isfinite(unc) & (unc >= 0)]


def build_solubility_lookup(df, solvent_smiles=None):
    """
    {solute_smiles: (logS, uncertainty)} with only finite predictions.
    First valid row per solute is used (as in the previous implementation).
    """
    if solvent_smiles is not None:
        df = df[df['Solvent'] == solvent_smiles]
    df = _valid_solprop_rows(df).drop_duplicates(subset='Solute', keep='first')
    return dict(zip(df['Solute'],
                    zip(df[LOGS_COL].astype(float), df[LOGS_UNCERTAINTY_COL].astype(float))))


def build_dgsolv_lookup(df, solvent_smiles=None):
    """{solute_smiles: (dGsolv298 [kcal/mol], uncertainty)} with only finite predictions."""
    if solvent_smiles is not None:
        df = df[df['Solvent'] == solvent_smiles]
    dg = pd.to_numeric(df[DGSOLV_COL], errors='coerce')
    unc = pd.to_numeric(df[DGSOLV_UNCERTAINTY_COL], errors='coerce')
    df = df[np.isfinite(dg) & np.isfinite(unc) & (unc >= 0)].drop_duplicates(subset='Solute', keep='first')
    return dict(zip(df['Solute'], zip(df[DGSOLV_COL].astype(float), df[DGSOLV_UNCERTAINTY_COL].astype(float))))


# ----------------------------------------------------------------------
# Locating prediction output files
# ----------------------------------------------------------------------

def _solvent_name_variants(solvent):
    """Spellings a rejection output file may use for `solvent`."""
    variants = {solvent, solvent.replace(' ', '')}
    if solvent in SOLVENT_SPELLING:
        variants.add(SOLVENT_SPELLING[solvent])
    return variants


def find_rejection_files(solvent, directory=REJECTION_OUTPUT_DIR):
    """
    CSVs in `directory` whose file name contains the solvent name, in either the
    display spelling ('Dimethyl formamide') or the permeance-table spelling
    ('Dimethylformamide').

    The match is anchored at non-alphanumeric boundaries so that one solvent
    cannot match another's file: 'Ethanol' is a plain substring of 'Methanol',
    and would otherwise pick up the methanol predictions.
    """
    patterns = [
        re.compile(r'(?<![a-z0-9])' + re.escape(v.lower()) + r'(?![a-z0-9])')
        for v in _solvent_name_variants(solvent)
    ]
    matches = [
        path for path in sorted(glob.glob(os.path.join(directory, '*.csv')))
        if any(p.search(os.path.basename(path).lower()) for p in patterns)
    ]
    return matches


def find_solubility_files(solvent_smiles, directory=SOLUBILITY_OUTPUT_DIR):
    """
    CSVs in `directory` whose name carries `solvent_smiles` as an
    underscore-delimited token, e.g. 'appdata_CCO_result_id0.csv'.

    Matching whole tokens rather than substrings is essential here: solvent
    SMILES nest inside one another ('O' in 'CCO', 'CO' in 'CCO'), so a substring
    test would load water's predictions for every solvent. Case is significant,
    since lower case denotes aromatic atoms.
    """
    matches = []
    for path in sorted(glob.glob(os.path.join(directory, '*.csv'))):
        stem = os.path.basename(path).rsplit('.', 1)[0]
        if solvent_smiles in stem.split('_'):
            matches.append(path)
    return matches


def _concat_prediction_files(paths, description):
    if not paths:
        raise FileNotFoundError(f"No prediction files found for {description}")
    frames = [pd.read_csv(path) for path in paths]
    return pd.concat(frames, ignore_index=True)


def load_rejection_predictions(solvent, directory=REJECTION_OUTPUT_DIR):
    """Concatenated rejection predictions for `solvent` from every matching file."""
    paths = find_rejection_files(solvent, directory)
    return _concat_prediction_files(
        paths, f"solvent {solvent!r} in {directory}"), paths


def load_solubility_predictions(solvent, solvent_smiles, directory=SOLUBILITY_OUTPUT_DIR):
    """Concatenated SolProp predictions for `solvent` from every matching file."""
    paths = find_solubility_files(solvent_smiles, directory)
    return _concat_prediction_files(
        paths, f"solvent {solvent!r} (SMILES {solvent_smiles!r}) in {directory}"), paths


def build_rejection_lookup(rejections_df):
    """{(membrane, solute_smiles): array of ensemble predictions}, only if all folds are finite."""
    df = rejections_df.drop_duplicates(subset=['membrane', 'solute_smiles'], keep='first')
    values = df[REJECTION_COLUMNS].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    keys = zip(df['membrane'][valid], df['solute_smiles'][valid])
    return dict(zip(keys, values[valid]))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# NF recovery figure of merit (membrane selection)
# ----------------------------------------------------------------------

def ratio_label(cratio_0, cratio_target):
    return f'{cratio_0:g}_to_{cratio_target:g}'


def nf_recovery_table_path(cratio_0, cratio_target):
    return os.path.join(NF_RECOVERY_TABLE_DIR, f'nf_recovery_table_{ratio_label(cratio_0, cratio_target)}.csv')


def rejection_from_x(x):
    return 1 - np.power(10.0, -np.asarray(x, dtype=float))


def x_from_rejection(r):
    """-log10(1 - R), R capped at the largest tabulated rejection."""
    r_max = rejection_from_x(NF_RECOVERY_GRID_X[-1])
    return -np.log10(1 - np.minimum(np.asarray(r, dtype=float), r_max))


def nf_ternary_recovery(r1, r2, log_d, solvent, permeance, cratio_0, cratio_target):
    """
    Recovery of the main solute (solute 1) in the ternary NF separation of the TEA (impurity removal: retentate
    cascade if the main solute is the better rejected one, permeate cascade otherwise; model.energetics), for
    rejections r1, r2, diffusivity 10**log_d (both solutes), the solvent and its solvent permeance [m3/m2sPa].
    Same feed as model.dataset_calculations (main solute at max_reference_concentration, ratio cratio_0).
    0 if the target ratio cannot be reached (infeasible).
    """
    ref = NF_RECOVERY_REFERENCE
    pm = model.energetics.initiate_separation_parameters_appdata(solvent, permeance, 0.0)
    pm['R'] = [r1, r2]
    pm['L'] = [model.energetics.solute_permeance_from_rejection(r, ref['molar_volume'], permeance, DP, T=T)
               for r in (r1, r2)]
    pm['nu'] = [ref['molar_volume']] * 2
    pm['solubility'] = [ref['solubility']] * 2
    pm['D'] = [10.0 ** log_d] * 2
    pm['M'] = [ref['mw']] * 2
    c_ref = min(0.25 * ref['solubility'], ref['max_reference_concentration'])
    cfeed = [c_ref, c_ref / cratio_0] if cratio_0 >= 1 else [cratio_0 * c_ref, c_ref]
    cascade = (model.energetics.targeted_ternary_permeate_nf_cascade if r2 > r1
               else model.energetics.targeted_ternary_retentate_nf_cascade)
    try:
        with np.errstate(all='ignore'):
            recovery = cascade(cfeed, cratio_target, pm)[1]
    except Exception:
        return 0.0
    recovery = float(recovery)
    return recovery if np.isfinite(recovery) and recovery > 0 else 0.0


def _nf_recovery_worker(task):
    return nf_ternary_recovery(*task)


def build_nf_recovery_table(cratio_0, cratio_target, n_processes=None):
    """NF recovery on the (solvent, x1, x2, log10 D) grid; one row per grid point."""
    perm_df = pd.read_csv("data/appdata/permeance_data.csv", index_col=0)
    rows, tasks = [], []
    for solvent in SOLVENTS:
        permeance = float(perm_df[SOLVENT_SPELLING[solvent]].dropna().median()) * 1e-8 / 3600  # LMH/bar -> SI
        for x1 in NF_RECOVERY_GRID_X:
            for x2 in NF_RECOVERY_GRID_X:
                for log_d in NF_RECOVERY_GRID_LOG_D:
                    r1, r2 = float(rejection_from_x(x1)), float(rejection_from_x(x2))
                    rows.append({'solvent': solvent, 'permeance': permeance, 'x1': x1, 'x2': x2,
                                 'log10_D': log_d, 'R1': r1, 'R2': r2})
                    tasks.append((r1, r2, log_d, solvent, permeance, cratio_0, cratio_target))
    n_processes = n_processes or int(os.environ.get('SLURM_CPUS_PER_TASK', os.cpu_count() or 1))
    print(f"Building the NF recovery table ({ratio_label(cratio_0, cratio_target)}): {len(tasks)} grid points, "
          f"{n_processes} processes", flush=True)
    if n_processes > 1:
        with mp.Pool(n_processes) as pool:
            recoveries = pool.map(_nf_recovery_worker, tasks, chunksize=16)
    else:
        recoveries = [_nf_recovery_worker(t) for t in tasks]
    table = pd.DataFrame(rows)
    table['recovery'] = recoveries
    table['cratio_0'], table['cratio_target'] = cratio_0, cratio_target
    return table


def load_nf_recovery_table(cratio_0, cratio_target, n_processes=None):
    """NF recovery table of the concentration ratio: read from NF_RECOVERY_TABLE_DIR, built (and saved) only if missing."""
    path = nf_recovery_table_path(cratio_0, cratio_target)
    if os.path.exists(path):
        table = pd.read_csv(path)
        print(f"NF recovery table: {path}", flush=True)
    else:
        table = build_nf_recovery_table(cratio_0, cratio_target, n_processes)
        os.makedirs(NF_RECOVERY_TABLE_DIR, exist_ok=True)
        tmp_path = f'{path}.{os.getpid()}.tmp'  # atomic write: parallel jobs never read a partial table
        table.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
        print(f"NF recovery table written to {path}", flush=True)
    # the table must match the grid of this script (otherwise delete it to rebuild)
    same_grid = (set(table['solvent']) >= set(SOLVENTS)
                 and np.allclose(np.unique(table['x1']), NF_RECOVERY_GRID_X)
                 and np.allclose(np.unique(table['log10_D']), NF_RECOVERY_GRID_LOG_D))
    if not same_grid:
        raise ValueError(f'{path} does not match NF_RECOVERY_GRID_X / NF_RECOVERY_GRID_LOG_D / SOLVENTS; '
                         'delete it to rebuild')
    return table


class NFRecoveryFoM:
    """
    Figure of merit of the ternary-separation membrane: NF product recovery at the target purity, interpolated
    (linear in -log10(1 - R) and log10 D) from the NF recovery table of one solvent. The diffusivity of a pair is
    the geometric mean of the two solutes (the table assumes equal diffusivities).
    """

    def __init__(self, table, solvent):
        import scipy.interpolate
        t = table[table['solvent'] == solvent].sort_values(['x1', 'x2', 'log10_D'])
        values = t['recovery'].to_numpy(dtype=float).reshape(
            len(NF_RECOVERY_GRID_X), len(NF_RECOVERY_GRID_X), len(NF_RECOVERY_GRID_LOG_D))
        self.interpolator = scipy.interpolate.RegularGridInterpolator(
            (NF_RECOVERY_GRID_X, NF_RECOVERY_GRID_X, NF_RECOVERY_GRID_LOG_D), values)

    def __call__(self, r1, r2, log_d):
        r1, r2 = np.broadcast_arrays(np.asarray(r1, dtype=float), np.asarray(r2, dtype=float))
        x_lo, x_hi = NF_RECOVERY_GRID_X[0], NF_RECOVERY_GRID_X[-1]
        points = np.stack([np.clip(x_from_rejection(r1), x_lo, x_hi), np.clip(x_from_rejection(r2), x_lo, x_hi),
                           np.full(r1.shape, np.clip(log_d, NF_RECOVERY_GRID_LOG_D[0], NF_RECOVERY_GRID_LOG_D[-1]))],
                          axis=-1)
        return self.interpolator(points.reshape(-1, 3)).reshape(r1.shape)


def membrane_scores(r1, r2, fom=None, log_d=None):
    """
    Score of each membrane (higher = better) for rejection arrays r1, r2 (..., membrane):
    fom None: selectivity (1 - R2) / (1 - R1); otherwise NF recovery (fom) with the selectivity as tie-break.
    """
    selectivity = (1 - r2) / (1 - r1 + 1e-5)
    if fom is None:
        return selectivity
    tie_break = np.arctan(np.log10(np.maximum(selectivity, 1e-300))) / np.pi + 0.5   # in (0, 1), monotonic
    return fom(r1, r2, log_d) + 1e-6 * tie_break


def select_membrane(rej_1, rej_2, rng, error_model=None, fom=None, log_d=None):
    """
    Select the ternary-separation membrane on the ensemble-mean predictions and estimate, by Monte Carlo, the
    probability of each membrane being the best one.
    Criterion: fom None: selectivity; otherwise NF recovery (NFRecoveryFoM at diffusivity 10**log_d).
    Sampling: error_model None: independent Gaussian ensemble sampling ('ensemble');
    otherwise RejectionErrorModel sampling ('binned').
    """
    membrane_names = list(rej_1)
    mean_1 = np.array([rej_1[mem].mean() for mem in membrane_names])
    mean_2 = np.array([rej_2[mem].mean() for mem in membrane_names])
    membrane = membrane_names[int(np.argmax(membrane_scores(mean_1, mean_2, fom, log_d)))]

    if error_model is None:
        samples_1, samples_2 = [], []
        for mem in membrane_names:  # same draw order as before (solute 2, then solute 1)
            samples_2.append(sample_rejection(rej_2[mem], N_MC_MEMBRANE, rng))
            samples_1.append(sample_rejection(rej_1[mem], N_MC_MEMBRANE, rng))
        samples_1, samples_2 = np.column_stack(samples_1), np.column_stack(samples_2)
    else:
        z = error_model.pair_normals(N_MC_MEMBRANE, rng, len(membrane_names))
        samples_1 = np.column_stack([error_model.transform(mean_1[j], z[:, 0, j]) for j in range(len(membrane_names))])
        samples_2 = np.column_stack([error_model.transform(mean_2[j], z[:, 1, j]) for j in range(len(membrane_names))])
    counts = np.bincount(np.argmax(membrane_scores(samples_1, samples_2, fom, log_d), axis=1),
                         minlength=len(membrane_names))
    probabilities = {mem: float(counts[i] / N_MC_MEMBRANE)
                     for i, mem in enumerate(membrane_names)}

    return membrane, probabilities[membrane], probabilities


def select_binary_membrane(rej_1):
    """Membrane with the highest ensemble-mean rejection of the main solute (concentration step)."""
    return max(rej_1, key=lambda mem: rej_1[mem].mean())


def generator_func(dset1, dset2, rejection_uncertainty=REJECTION_UNCERTAINTY, rho=REJECTION_RHO,
                   rho_m=REJECTION_RHO_MEMBRANES, membrane_selection=MEMBRANE_SELECTION, cratio_0=CRATIO_0,
                   cratio_target=CRATIO_TARGET, n_processes=None):
    # Everything in SI units and molar concentrations (mol/m3) in the final CSV
    rng = np.random.default_rng(SEED)
    if rejection_uncertainty == 'binned':
        error_model = RejectionErrorModel(rho=rho, rho_m=rho_m)
    elif rejection_uncertainty == 'ensemble':
        error_model = None
    else:
        raise ValueError(f"rejection_uncertainty must be 'binned' or 'ensemble', not {rejection_uncertainty!r}")
    print(f"Rejection uncertainty: {rejection_uncertainty}" + (f" ({error_model})" if error_model else ''),
          flush=True)
    if membrane_selection == 'recovery':
        recovery_table = load_nf_recovery_table(cratio_0, cratio_target, n_processes)  # built once per ratio
    elif membrane_selection == 'selectivity':
        recovery_table = None
    else:
        raise ValueError(f"membrane_selection must be 'recovery' or 'selectivity', not {membrane_selection!r}")
    print(f"Membrane selection: {membrane_selection}"
          + (f" (NF recovery at {ratio_label(cratio_0, cratio_target)})" if recovery_table is not None else ''),
          flush=True)

    perm_df = pd.read_csv("data/appdata/permeance_data.csv", index_col=0)
    solvent_df = pd.read_csv("data/appdata/solvents_appcat.csv", index_col=0)
    lookup_df = pd.read_csv("data/appdata/samples/similarity_thresholds_33_66.csv")
    target_path = 'data/appdata/tea_samples/'

    samples_df = pd.read_csv(f'data/appdata/samples/{dset1}_{dset2}_samples.csv')
    col_1 = 'input_solute_' + dset1
    col_2 = 'input_solute_' + dset2

    # Similarity level (once per file)
    low_thr, high_thr = get_similarity_thresholds(lookup_df, dset1, dset2)
    similarity_levels = classify_similarity(samples_df['similarity'], low_thr, high_thr)

    # Solvent-independent solute properties (expensive part, computed once)
    all_solutes = pd.concat([samples_df[col_1], samples_df[col_2]]).dropna().astype(str)
    solute_props = get_solute_properties(all_solutes)
    solprop_eligible = {smi: is_solprop_eligible(smi) for smi in set(all_solutes)}
    n_ineligible = sum(not ok for ok in solprop_eligible.values())
    print(f"{n_ineligible}/{len(solprop_eligible)} solutes contain elements outside SolProp's "
          f"domain ({', '.join(sorted(SOLPROP_ELEMENTS))}); their pairs are skipped", flush=True)

    sample_records = samples_df.to_dict('records')

    solubility_raw = {}
    for name, smi in SOLUBILITY_FILE_SMILES.items():
        solubility_raw[name], paths = load_solubility_predictions(name, smi)
        print(f"Solubility {name} ({smi}): {len(solubility_raw[name]):,} rows from "
              f"{len(paths)} file(s): {', '.join(os.path.basename(p) for p in paths)}",
              flush=True)
    extractor_lookups = {}

    for solvent in SOLVENTS:
        solvent_smiles = solvent_df.loc[solvent, 'solvent_smiles']
        extractor_solvent = solvent_df.loc[solvent, 'extractor']
        extractor_solvent_smiles = solvent_df.loc[extractor_solvent, 'solvent_smiles']
        solvent_viscosity = solvent_df.loc[solvent, 'viscosity']  # Pa s
        solvent_density = solvent_df.loc[solvent, 'density']      # kg/m3

        perm_col = SOLVENT_SPELLING[solvent]
        membranes = perm_df[perm_df[perm_col].notna()].index.tolist()

        solubility_lookup = build_solubility_lookup(solubility_raw[solvent], solvent_smiles)
        dgsolv_lookup = build_dgsolv_lookup(solubility_raw[solvent], solvent_smiles)
        if extractor_solvent not in extractor_lookups:
            extractor_lookups[extractor_solvent] = build_dgsolv_lookup(
                solubility_raw[extractor_solvent])
        extractor_lookup = extractor_lookups[extractor_solvent]

        fom = NFRecoveryFoM(recovery_table, solvent) if recovery_table is not None else None

        rejections_df, rejection_paths = load_rejection_predictions(solvent)
        print(f"Rejection {solvent}: {len(rejections_df):,} rows from "
              f"{len(rejection_paths)} file(s): "
              f"{', '.join(os.path.basename(p) for p in rejection_paths)}", flush=True)
        rejection_lookup = build_rejection_lookup(rejections_df)

        records = []
        skipped = Counter()

        for pair_idx, (sample_row, similarity_level) in enumerate(
                zip(sample_records, similarity_levels)):

            smiles_1 = sample_row[col_1]
            smiles_2 = sample_row[col_2]
            props_1 = solute_props.get(str(smiles_1))
            props_2 = solute_props.get(str(smiles_2))
            if props_1 is None or props_2 is None:
                skipped['invalid_smiles'] += 1
                continue
            if not (solprop_eligible[str(smiles_1)] and solprop_eligible[str(smiles_2)]):
                skipped['solprop_ineligible_elements'] += 1
                continue

            # Solubility predictions (only finite values are in the lookups)
            solprop_1 = solubility_lookup.get(smiles_1)
            solprop_2 = solubility_lookup.get(smiles_2)
            if solprop_1 is None or solprop_2 is None:
                skipped['missing_solubility'] += 1
                continue

            # Solvation free energies (partition coefficient solvent -> extractor)
            dg_1 = dgsolv_lookup.get(smiles_1)
            dg_2 = dgsolv_lookup.get(smiles_2)
            ext_1 = extractor_lookup.get(smiles_1)
            ext_2 = extractor_lookup.get(smiles_2)
            if dg_1 is None or dg_2 is None or ext_1 is None or ext_2 is None:
                skipped['missing_dgsolv'] += 1
                continue

            # Rejection predictions (only fully finite ensembles are in the lookup)
            rej_1, rej_2 = {}, {}
            rej_1_binary = {}  # concentration of solute 1 only needs its own rejection
            for mem in membranes:
                r1 = rejection_lookup.get((mem, smiles_1))
                r2 = rejection_lookup.get((mem, smiles_2))
                if r1 is not None:
                    rej_1_binary[mem] = r1
                if r1 is not None and r2 is not None:
                    rej_1[mem] = r1
                    rej_2[mem] = r2
            if not rej_1:
                skipped['missing_rejection'] += 1
                continue

            # 1. Membrane selection (recovery: diffusivity = geometric mean of the two solutes)
            log_d = 0.5 * (np.log10(diffusivity(props_1['radius'], solvent_viscosity))
                           + np.log10(diffusivity(props_2['radius'], solvent_viscosity)))
            membrane, membrane_confidence, membrane_probabilities = select_membrane(
                rej_1, rej_2, rng, error_model, fom, log_d)
            mean_selectivity = {mem: (1 - rej_2[mem].mean()) / (1 - rej_1[mem].mean() + 1e-5) for mem in rej_1}
            membrane_most_selective = max(mean_selectivity, key=mean_selectivity.get)
            expected_nf_recovery = (float(fom(rej_1[membrane].mean(), rej_2[membrane].mean(), log_d))
                                    if fom is not None else np.nan)

            permeance = perm_df.loc[membrane, perm_col] * 1e-8 / 3600  # LMH/bar -> m3/m2sPa
            membrane_binary = select_binary_membrane(rej_1_binary)

            # 2. Sample rejections and solubilities
            if error_model is None:
                rejection_samples_1 = sample_rejection(rej_1[membrane], N_SAMPLES, rng)
                rejection_samples_2 = sample_rejection(rej_2[membrane], N_SAMPLES, rng)
            else:
                # z[:, solute, k]: k = 0 ternary membrane, k = 1 concentration membrane (if different)
                z_rejection = error_model.pair_normals(N_SAMPLES, rng, 2)
                rejection_samples_1 = error_model.transform(rej_1[membrane].mean(), z_rejection[:, 0, 0])
                rejection_samples_2 = error_model.transform(rej_2[membrane].mean(), z_rejection[:, 1, 0])
            pure_1 = pure_solute_concentration(props_1)
            pure_2 = pure_solute_concentration(props_2)
            solubility_samples_1 = sample_solubility(*solprop_1, N_SAMPLES, rng, max_concentration=pure_1)
            solubility_samples_2 = sample_solubility(*solprop_2, N_SAMPLES, rng, max_concentration=pure_2)
            log_partition_1 = sample_log_partition(dg_1, ext_1, N_SAMPLES, rng)
            log_partition_2 = sample_log_partition(dg_2, ext_2, N_SAMPLES, rng)
            ext_solubility_samples_1 = solubility_samples_1 * np.power(10.0, log_partition_1)  # not capped (see above)
            ext_solubility_samples_2 = solubility_samples_2 * np.power(10.0, log_partition_2)

            solute_permeance_1 = model.energetics.solute_permeance_from_rejection(
                rejection_samples_1, props_1['molar_volume'], permeance, DP, T=T)
            solute_permeance_2 = model.energetics.solute_permeance_from_rejection(
                rejection_samples_2, props_2['molar_volume'], permeance, DP, T=T)

            # 3. Concentration (binary) membrane: highest rejection of solute 1. Same membrane as
            # the ternary one -> same samples; otherwise sampled after the ternary draws
            if membrane_binary == membrane:
                permeance_binary = permeance
                rejection_samples_binary_1 = rejection_samples_1
                solute_permeance_binary_1 = solute_permeance_1
            else:
                permeance_binary = perm_df.loc[membrane_binary, perm_col] * 1e-8 / 3600
                if error_model is None:
                    rejection_samples_binary_1 = sample_rejection(rej_1_binary[membrane_binary], N_SAMPLES, rng)
                else:  # other membrane: correlated with the ternary-membrane samples of solute 1 (rho_m)
                    rejection_samples_binary_1 = error_model.transform(
                        rej_1_binary[membrane_binary].mean(), z_rejection[:, 0, 1])
                solute_permeance_binary_1 = model.energetics.solute_permeance_from_rejection(
                    rejection_samples_binary_1, props_1['molar_volume'], permeance_binary, DP, T=T)

            sampled = np.vstack([
                rejection_samples_1, rejection_samples_2,
                solubility_samples_1, solubility_samples_2,
                ext_solubility_samples_1, ext_solubility_samples_2,
                solute_permeance_1, solute_permeance_2,
                rejection_samples_binary_1, solute_permeance_binary_1,
            ])
            if not np.isfinite(sampled).all():
                skipped['non_finite_sampled_values'] += 1
                continue

            pair_values = {
                'pair_idx': pair_idx,
                'solute_smiles_1': smiles_1,
                'solute_smiles_2': smiles_2,
                'solvent': solvent,
                'solvent_smiles': solvent_smiles,
                'solvent_viscosity': solvent_viscosity,  # Pa s
                'solvent_density': solvent_density,      # kg/m3
                'extractor_solvent': extractor_solvent,
                'extractor_solvent_smiles': extractor_solvent_smiles,
                'membrane': membrane,                    # = best_membrane_ternary (backwards compatibility)
                'best_membrane_ternary': membrane,
                'best_membrane_binary': membrane_binary,
                'permeance_binary': permeance_binary,    # m3/m2sPa, of best_membrane_binary
                'membrane_selection_confidence': membrane_confidence,
                'membrane_selection_probabilities': json.dumps(membrane_probabilities),
                'membrane_selection_criterion': membrane_selection,
                'membrane_selection_cratio': ratio_label(cratio_0, cratio_target) if fom is not None else '',
                'expected_nf_recovery': expected_nf_recovery,  # NF recovery table, ensemble-mean rejections
                'best_membrane_selectivity': membrane_most_selective,  # highest ensemble-mean selectivity
                'permeance': permeance,                  # m3/m2sPa
                'solute_diffusivity_1': diffusivity(props_1['radius'], solvent_viscosity),  # m2/s
                'solute_diffusivity_2': diffusivity(props_2['radius'], solvent_viscosity),  # m2/s
                'solute_radius_1': props_1['radius'],    # m
                'solute_radius_2': props_2['radius'],    # m
                'radius_method_1': props_1['radius_method'],
                'radius_method_2': props_2['radius_method'],
                'solute_density_1': STANDARD_SOLUTE_DENSITY,  # kg/m3
                'solute_density_2': STANDARD_SOLUTE_DENSITY,  # kg/m3
                'solute_mw_1': props_1['mw'],            # kg/mol
                'solute_mw_2': props_2['mw'],            # kg/mol
                'solute_molar_volume_1': props_1['molar_volume'],  # m3/mol
                'solute_molar_volume_2': props_2['molar_volume'],  # m3/mol
                'similarity_level': similarity_level,
                'rejection_uncertainty': rejection_uncertainty,
                'rejection_rho': error_model.rho if error_model else np.nan,
                'rejection_rho_membranes': error_model.rho_m if error_model else np.nan,
                # ensemble-mean predictions (the samples scatter around these)
                'solute_rejection_mean_1': float(rej_1[membrane].mean()),
                'solute_rejection_mean_2': float(rej_2[membrane].mean()),
                'solute_rejection_binary_mean_1': float(rej_1_binary[membrane_binary].mean()),
            }

            for sample_idx in range(N_SAMPLES):
                records.append({
                    **sample_row,
                    **pair_values,
                    'sample_idx': sample_idx,
                    'solute_solubility_1': solubility_samples_1[sample_idx],                # mol/m3
                    'solute_solubility_2': solubility_samples_2[sample_idx],                # mol/m3
                    'solute_extractor_solubility_1': ext_solubility_samples_1[sample_idx],  # mol/m3
                    'solute_extractor_solubility_2': ext_solubility_samples_2[sample_idx],  # mol/m3
                    'solute_log_partition_1': log_partition_1[sample_idx],  # log10(c_extractor / c_solvent)
                    'solute_log_partition_2': log_partition_2[sample_idx],
                    'solute_rejection_1': rejection_samples_1[sample_idx],
                    'solute_rejection_2': rejection_samples_2[sample_idx],
                    'solute_permeance_1': solute_permeance_1[sample_idx],                   # SI
                    'solute_permeance_2': solute_permeance_2[sample_idx],                   # SI
                    # solute 1 on best_membrane_binary (concentration step)
                    'solute_rejection_binary_1': rejection_samples_binary_1[sample_idx],
                    'solute_permeance_binary_1': solute_permeance_binary_1[sample_idx],     # SI
                })

        n_pairs = len(sample_records)
        n_valid = n_pairs - sum(skipped.values())
        skip_info = ', '.join(f'{k}: {v}' for k, v in skipped.items()) or 'none'
        print(f"{dset1}-{dset2}-{solvent}: {n_valid}/{n_pairs} pairs valid, "
              f"{len(records)} records (skipped - {skip_info})", flush=True)

        out_path = f'{target_path}{dset1}_{dset2}_{solvent}.csv'
        if records:
            pd.DataFrame(records).to_csv(out_path, index=False)
        else:
            print(f"No valid records for {dset1}-{dset2}-{solvent}, skipping.")
            if os.path.exists(out_path):
                print(f"WARNING: stale output from a previous run still exists: {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dset1')
    parser.add_argument('dset2')
    parser.add_argument('--rejection-uncertainty', choices=['binned', 'ensemble'], default=REJECTION_UNCERTAINTY,
                        help=f'rejection sampling method (default: {REJECTION_UNCERTAINTY})')
    parser.add_argument('--rho', type=float, default=REJECTION_RHO,
                        help=f'binned: error correlation of the two solutes on the same membrane (default: {REJECTION_RHO})')
    parser.add_argument('--rho-membranes', type=float, default=REJECTION_RHO_MEMBRANES,
                        help='binned: error correlation of the same solute on different membranes '
                             '(default: NF10K estimate of the error model)')
    parser.add_argument('--membrane-selection', choices=['recovery', 'selectivity'], default=MEMBRANE_SELECTION,
                        help=f'criterion of the ternary-separation membrane (default: {MEMBRANE_SELECTION})')
    parser.add_argument('--cratio-0', type=float, default=CRATIO_0,
                        help=f'recovery: feed ratio main solute / impurity (default: {CRATIO_0})')
    parser.add_argument('--cratio-target', type=float, default=CRATIO_TARGET,
                        help=f'recovery: target ratio (default: {CRATIO_TARGET})')
    parser.add_argument('--n-processes', type=int, default=None,
                        help='processes for building the NF recovery table (default: SLURM_CPUS_PER_TASK or all cores)')
    args = parser.parse_args()

    generator_func(dset1=args.dset1, dset2=args.dset2, rejection_uncertainty=args.rejection_uncertainty, rho=args.rho,
                   rho_m=args.rho_membranes, membrane_selection=args.membrane_selection, cratio_0=args.cratio_0,
                   cratio_target=args.cratio_target, n_processes=args.n_processes)
