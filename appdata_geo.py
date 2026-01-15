import pandas as pd
import numpy as np

# Filter invalid SMILES
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors3D, rdMolDescriptors

import sys

def prep_conformers(smiles, n_conf=10):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []

    mol = Chem.AddHs(mol)
    mol.UpdatePropertyCache(strict=False)  # recomputes ring info and other properties

    params = AllChem.ETKDGv3()
    params.numThreads = 0
    try:
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params)
    except Exception as e:
        return None, []
    for cid in cids:
        # Try MMFF first
        try:
            res = AllChem.MMFFOptimizeMolecule(mol, confId=cid)
            if res == 0:
                continue  # success
        except Exception:
            pass

        # If MMFF fails, try UFF
        try:
            AllChem.UFFOptimizeMolecule(mol, confId=cid)
        except Exception:
            pass
    return mol, cids

def conf_energy_mmff(mol, cid):
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant='MMFF94s')
        if props is None:
            return None
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
        return ff.CalcEnergy() if ff is not None else None
    except:
        try:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            return ff.CalcEnergy() if ff is not None else None
        except:
            return None

def npr_rog(mol, cid, smiles):
    # PMI1 <= PMI2 <= PMI3
    pmi1 = Descriptors3D.PMI1(mol, confId=cid)
    pmi2 = Descriptors3D.PMI2(mol, confId=cid)
    pmi3 = Descriptors3D.PMI3(mol, confId=cid)
    # Normalized principal ratios (RDKit convenience)
    npr1 = Descriptors3D.NPR1(mol, confId=cid)  # pmi1/pmi3
    npr2 = Descriptors3D.NPR2(mol, confId=cid)  # pmi2/pmi3
    rog  = Descriptors3D.RadiusOfGyration(mol, confId=cid)
    asph = Descriptors3D.Asphericity(mol, confId=cid)
    ecc  = Descriptors3D.Eccentricity(mol, confId=cid)
    isf  = Descriptors3D.InertialShapeFactor(mol, confId=cid)
    sph  = Descriptors3D.SpherocityIndex(mol, confId=cid)
    return dict(solute_smiles=smiles, NPR1=npr1, NPR2=npr2, RoG=rog, Asphericity=asph,
                Eccentricity=ecc, InertialShapeFactor=isf, SpherocityIndex=sph)

def lowest_energy_npr(smiles):
    mol, cids = prep_conformers(smiles)
    if not cids:  # no conformers generated
        return None
    
    energies = [(cid, conf_energy_mmff(mol, cid)) for cid in cids]
    energies = [(cid,e) for cid,e in energies if e is not None]
    
    if not energies:  # no valid energies
        cid_min = cids[0]
    else:
        cid_min = min(energies, key=lambda x: x[1])[0]
    
    return npr_rog(mol, cid_min, smiles)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python appdata_geo.py <set>")
        sys.exit(1)

    dataset = sys.argv[1]

    # CATALYSTS

    data_df = pd.read_csv(f'data/appdata/samples/unique_solutes/{dataset}_unique_solutes.csv')
    smiles_type = 'input_solute' # stripped or full
    smiles_list = data_df[smiles_type].tolist()

    smiles_list = [smi for smi in smiles_list if '.' not in smi and Chem.MolFromSmiles(smi) is not None]

    stats = [lowest_energy_npr(smi) for smi in smiles_list]
    stats = [s for s in stats if s is not None]

    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(f'results_appdata/geo/{dataset}_geo_stats.csv', index=False)