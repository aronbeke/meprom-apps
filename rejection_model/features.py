'''
Feature columns of the rejection model and processing of prediction inputs.

The column order is part of the model: the continuous extra features are standardized with the scaler stored in the
checkpoints, and continuous + categorical features are appended to the atom features of the solute and the solvent
graphs in this order.
'''
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

MEMBRANE_DATA_PATH = 'data/rejection_model/membrane_data.csv'
SOLVENT_DATA_PATH = 'data/rejection_model/solvent_data.csv'

# One-hot columns of the categorical membrane and process configuration features (fixed order)
MEMBRANE_COLUMNS = ['membrane_NF90', 'membrane_PMS600', 'membrane_DM500', 'membrane_GMT-oNF-2', 'membrane_NF270',
                    'membrane_DM150', 'membrane_SS336', 'membrane_PBI', 'membrane_DM300']
PROCESS_CONFIGURATION_COLUMNS = ['process_configuration_CF', 'process_configuration_DE']

SOLVENT_PROPERTIES = ['solvent_mw', 'solvent_logp', 'solvent_viscosity', 'solvent_density',
                      'solvent_dielectric_constant', 'solvent_dd', 'solvent_dp', 'solvent_dh', 'solvent_molar_volume']
SOLUTE_PROPERTIES = ['solute_mw', 'solute_logp']

SMILES_COLUMNS = ['solute_smiles', 'solvent_smiles']
TARGET_COLUMN = ['rejection']

# Columns a prediction input file must provide (one row per solute-solvent-membrane-condition record)
INPUT_COLUMNS = ['solute_smiles', 'solvent', 'membrane', 'pressure', 'temperature', 'permeance',
                 'process_configuration']

# Alternative solvent spellings (e.g. of the appdata solvent tables) -> name in SOLVENT_DATA_PATH
SOLVENT_ALIASES = {'Dimethyl formamide': 'Dimethylformamide', 'Methyl tetrahydrofuran': '2-Methyltetrahydrofuran'}


def feature_columns():
    '''Returns smiles_columns, target_column, extra_continuous_columns, extra_categorical_columns.'''
    extra_continuous = ['mwco', 'contact_angle', 'zeta_potential', 'permeance', 'pressure', 'temperature']
    extra_continuous += SOLVENT_PROPERTIES + SOLUTE_PROPERTIES
    extra_categorical = ['contact_angle_missing', 'zeta_potential_missing']
    extra_categorical += MEMBRANE_COLUMNS + PROCESS_CONFIGURATION_COLUMNS
    return list(SMILES_COLUMNS), list(TARGET_COLUMN), extra_continuous, extra_categorical


def _mol_wt(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolWt(mol) if mol else None


def _mol_logp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.MolLogP(mol) if mol else None


def one_hot(df, feature, one_hot_columns):
    '''One-hot columns <feature>_<value> in the given order; values without a column get all zeros.'''
    for col in one_hot_columns:
        value = col[len(feature) + 1:]
        df[col] = (df[feature] == value).astype(int)
    return df


def process_input(df, membrane_data_path=MEMBRANE_DATA_PATH, solvent_data_path=SOLVENT_DATA_PATH):
    '''
    Adds the model features to a prediction input (INPUT_COLUMNS): membrane properties (MWCO, contact angle, zeta
    potential and their missing-value indicators), solvent SMILES and properties, solute molecular weight and logP
    (RDKit), and the one-hot membrane and process configuration columns.
    Units: pressure bar, temperature degC, permeance L m-2 h-1 bar-1; process_configuration CF (cross-flow) or DE
    (dead-end).
    '''
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Missing input columns: {missing}')
    df = df.copy()

    membranes = pd.read_csv(membrane_data_path).set_index('membrane')
    unknown = sorted(set(df['membrane']) - set(membranes.index))
    if unknown:
        raise ValueError(f'Unknown membranes: {unknown}. Known: {sorted(membranes.index)}')
    for col in ['mwco', 'contact_angle', 'zeta_potential', 'contact_angle_missing', 'zeta_potential_missing']:
        df[col] = df['membrane'].map(membranes[col])

    solvents = pd.read_csv(solvent_data_path).set_index('solvent')
    solvent = df['solvent'].replace(SOLVENT_ALIASES)
    unknown = sorted(set(solvent) - set(solvents.index))
    if unknown:
        raise ValueError(f'Unknown solvents: {unknown}. Known: {sorted(solvents.index)}')
    for col in ['solvent_smiles'] + SOLVENT_PROPERTIES:
        df[col] = solvent.map(solvents[col])

    df['solute_mw'] = df['solute_smiles'].apply(_mol_wt)
    df['solute_logp'] = df['solute_smiles'].apply(_mol_logp)
    invalid = df['solute_mw'].isna()
    if invalid.any():
        raise ValueError(f'Invalid solute SMILES: {df.loc[invalid, "solute_smiles"].tolist()[:10]}')

    df = one_hot(df, 'membrane', MEMBRANE_COLUMNS)
    df = one_hot(df, 'process_configuration', PROCESS_CONFIGURATION_COLUMNS)
    return df
