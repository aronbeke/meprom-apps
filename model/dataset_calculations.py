import pandas as pd
import numpy as np
from math import floor
import model.energetics
import model.distribution_modeling

# ALL ENERGIES ARE MOLAR

def reduction_calculation(e_ref,e_novel):
    if e_ref == 0:
        return 0
    elif e_ref == float('inf') and e_novel != e_ref:
        return 1
    elif e_ref == float('inf') and e_novel == float('inf'):
        return 0
    else:
        return max(0,(e_ref-e_novel) / e_ref)


def is_equal(A,B):
    if A == float('inf') or B == float('inf'):
        return False
    elif B == 0 and A == 0:
        return True
    elif B == 0 and A != 0:
        return False
    
    if abs(A-B)/B < 0.001:
        return True
    else:
        return False


# TEA constants for ternary_separation_set
heat_integration_efficiency = 0.5

electricity_kg_co2_eq = {
    'EUR': 0.430,  # / kWh
    'USA': 0.438,
    'IND': 1.222,
    'CHN': 0.899
}

heat_kg_co2_eq = {
    'EUR': 0.457,
    'USA': 0.457,
    'IND': 0.457,
    'CHN': 0.457
}

electricity_usd = {
    'EUR': 0.449,
    'USA': 0.146,
    'IND': 0.117,
    'CHN': 0.088
}

heat_usd = {
    'EUR': 0.194,
    'USA': 0.053,
    'IND': 0.060,
    'CHN': 0.045
}

co2eq_membrane = 5.357  # kg CO2eq/m2
cost_membrane = 500 # USD/m2
membrane_lifetime = 8766  # h



# Result columns of one TEA row, in output order: (output column, key of the energetics result dict)
TEA_ENERGY_COLUMNS = [
    ('nf_ternary_energy', 'nf_ternary'), ('nf_nf_energy', 'nf-nf'), ('nf_nf_ternary_energy', 'nf-nf (ternary)'),
    ('nf_evap_energy', 'nf-eva'), ('nf_coupled_energy', 'nf-cpld'), ('nf_coupled_ternary_energy', 'nf-cpld (ternary)'),
    ('nf_coupled_nf_energy', 'nf-cpld (nf)'), ('nf_coupled_evap_energy', 'nf-cpld (eva)'),
    ('ext_nf_energy', 'ext-nf'), ('ext_evap_energy', 'ext-eva'), ('ext_coupled_energy', 'ext-cpld'),
    ('ext_coupled_nf_energy', 'ext-cpld (nf)'), ('ext_coupled_evap_energy', 'ext-cpld (eva)'),
]
# (output column prefix, route key); each route has _recovery, _no_stages and _total_area columns
TEA_ROUTE_COLUMNS = [
    ('nf_nf', 'nf-nf'), ('nf_evap', 'nf-eva'), ('nf_coupled', 'nf-cpld'),
    ('ext_nf', 'ext-nf'), ('ext_evap', 'ext-eva'), ('ext_coupled', 'ext-cpld'),
]
TEA_SOLVENT_CONSUMPTION_COLUMNS = [('tnf_solvent_consumption', 'tnf'), ('ext_solvent_consumption', 'ext')]
# production accounting per route (energetics.route_production); _total_area is the area of the same basis
TEA_PRODUCTION_COLUMNS = [('_production_rate', 'rate'),                  # mol/h
                          ('_specific_area', 'specific_area'),           # m2 h/mol (area / production rate)
                          ('_binary_utilization', 'binary_utilization')] # -, nan: no binary NF step
# best route (nf-cpld or ext-cpld of the best ternary technology): used for the cost / GWP reductions
TEA_BEST_PRODUCTION_COLUMNS = [('production_rate', 'rate'), ('membrane_area', 'area'),
                               ('specific_membrane_area', 'specific_area'),
                               ('binary_utilization', 'binary_utilization')]

TEA_STATUS_OK = 'ok'

# equilibrium stages of the extraction branch delivering solute 1 / 2 (energetics._extraction_product_stages;
# inf: infeasible extraction incl. > energetics.MAX_EXTRACTION_STAGES, nan: impurity (not a product))
TEA_EXTRACTION_STAGE_COLUMNS = [('ext_stages_A', 'ext-A'), ('ext_stages_B', 'ext-B')]

# Physical range of the solubilities [mol/m3] (solvent and extractor): above 1e5 mol/m3 exceeds the molar
# concentration of any pure liquid (water: 5.5e4 mol/m3); below 1e-10 mol/m3 (1e-13 mol/L) is under the
# lowest measured aqueous solubilities (AqSolDB: logS ~ -13). Outside: infeasible input (predictions
# extrapolated to non-physical values, which also give non-physical partition coefficients).
SOLUBILITY_BOUNDS = (1e-10, 1e5)
_TEA_SOLUBILITY_INPUTS = ['solute_solubility_1', 'solute_solubility_2',
                          'solute_extractor_solubility_1', 'solute_extractor_solubility_2']

# Inputs that must be finite numbers, and the subset that must also be strictly positive
_TEA_FINITE_INPUTS = ['permeance', 'solute_diffusivity_1', 'solute_diffusivity_2', 'solute_mw_1', 'solute_mw_2',
                      'solute_solubility_1', 'solute_solubility_2',
                      'solute_extractor_solubility_1', 'solute_extractor_solubility_2',
                      'solute_rejection_1', 'solute_rejection_2', 'solute_molar_volume_1', 'solute_molar_volume_2',
                      'solute_permeance_1', 'solute_permeance_2']
_TEA_POSITIVE_INPUTS = ['permeance', 'solute_diffusivity_1', 'solute_diffusivity_2', 'solute_mw_1', 'solute_mw_2',
                        'solute_solubility_1', 'solute_solubility_2',
                        'solute_extractor_solubility_1', 'solute_extractor_solubility_2',
                        'solute_molar_volume_1', 'solute_molar_volume_2']


def _tea_input_infeasibility(row):
    '''Reason why the row cannot be calculated (None if the inputs are usable).'''
    if row['extractor_solvent'] not in ('Water', 'Heptane'):
        return f"infeasible_input: unknown extractor solvent {row['extractor_solvent']!r}"
    for col in _TEA_FINITE_INPUTS:
        try:
            value = float(row[col])
        except (TypeError, ValueError):
            return f'infeasible_input: {col} is not numeric'
        if not np.isfinite(value):
            return f'infeasible_input: {col} is not finite'
        if col in _TEA_POSITIVE_INPUTS and value <= 0:
            return f'infeasible_input: {col} <= 0'
    low, high = SOLUBILITY_BOUNDS
    for col in _TEA_SOLUBILITY_INPUTS:
        value = float(row[col])
        if not (low <= value <= high):
            return f'infeasible_input: {col} outside the physical range [{low:g}, {high:g}] mol/m3'
    return None


def _write_tea_results(record, molar_energies, recoveries, no_of_stages, areas, solv_c, production):
    for col, key in TEA_ENERGY_COLUMNS:
        record[col] = molar_energies[key]
    for prefix, key in TEA_ROUTE_COLUMNS:
        record[prefix + '_recovery'] = recoveries[key]
        record[prefix + '_no_stages'] = no_of_stages[key]
        record[prefix + '_total_area'] = areas[key]
        for suffix, pkey in TEA_PRODUCTION_COLUMNS:
            record[prefix + suffix] = production[key][pkey]
    for col, key in TEA_SOLVENT_CONSUMPTION_COLUMNS:
        record[col] = solv_c[key]
    for col, key in TEA_EXTRACTION_STAGE_COLUMNS:
        record[col] = no_of_stages.get(key, float('nan'))


def _write_infeasible_tea_results(record, status):
    '''Fills every result column with the infeasible-separation values (same columns as a calculated row).'''
    inf = float('inf')
    _write_tea_results(record,
                       molar_energies={key: inf for _, key in TEA_ENERGY_COLUMNS},
                       recoveries={key: 0.0 for _, key in TEA_ROUTE_COLUMNS},
                       no_of_stages={key: inf for _, key in TEA_ROUTE_COLUMNS + TEA_EXTRACTION_STAGE_COLUMNS},
                       areas={key: inf for _, key in TEA_ROUTE_COLUMNS},
                       solv_c={key: inf for _, key in TEA_SOLVENT_CONSUMPTION_COLUMNS},
                       production={key: model.energetics._infeasible_production() for _, key in TEA_ROUTE_COLUMNS})
    record['lowest_energy'] = inf
    record['best_ternary'] = 'none'
    record['best_configuration'] = 'none'
    _write_best_production(record, model.energetics._infeasible_production())
    record['energy_reduction'] = 0.0
    for key in electricity_kg_co2_eq.keys():
        record[key + '_gwp_reduction'] = 0.0
    for key in electricity_usd.keys():
        record[key + '_cost_reduction'] = 0.0
    record['tea_status'] = status


# Options of ternary_separation_set / _ternary_separation_row
#   min_feed_concentration [mol/m3]: lower feed concentrations are infeasible (0: only zero)
#   concentration_membrane: membrane of the NF concentration after the ternary separation:
#       'binary'  : best_membrane_binary (highest rejection of solute 1; input columns permeance_binary,
#                   solute_rejection_binary_1, solute_permeance_binary_1), falls back to the ternary
#                   membrane if these are missing or invalid
#       'ternary' : the ternary-separation membrane
#   concentration_grid: None (parameter-set default) / 'linear' / 'log', see energetics.concentration_grid
#   concentration_model: None (parameter-set default) / 'branching' / 'continuous',
#       see energetics.simulate_binary_nf_cascade_for
#   operation_mode: None (parameter-set default) / 'semi-batch' / 'continuous', see energetics.route_production
TEA_DEFAULT_OPTIONS = {'min_feed_concentration': 0.0, 'concentration_membrane': 'binary',
                       'concentration_grid': None, 'concentration_model': None, 'operation_mode': None}

_BINARY_MEMBRANE_INPUTS = ['permeance_binary', 'solute_rejection_binary_1', 'solute_permeance_binary_1']


def _concentration_membrane(row, concentration_membrane):
    '''
    (source, membrane name, binary inputs or None) of the concentration step; source is 'binary' or
    'ternary' (the latter also as fallback when the binary-membrane inputs are missing / invalid).
    '''
    if concentration_membrane not in ('binary', 'ternary'):
        raise ValueError(f'Unknown concentration membrane option: {concentration_membrane}')
    ternary = ('ternary', row.get('best_membrane_ternary', row.get('membrane')), None)
    if concentration_membrane == 'ternary':
        return ternary
    try:
        values = {col: float(row[col]) for col in _BINARY_MEMBRANE_INPUTS}
    except (KeyError, TypeError, ValueError):
        return ternary
    if not all(np.isfinite(v) for v in values.values()) or values['permeance_binary'] <= 0 \
            or pd.isna(row.get('best_membrane_binary')):
        return ternary
    return 'binary', row['best_membrane_binary'], values


def _write_best_production(record, production):
    for col, key in TEA_BEST_PRODUCTION_COLUMNS:
        record[col] = production[key]


def _ternary_separation_row(idx, row, cratio_0, cratio_target, separation_type, max_reference_concentration,
                            options=None):
    '''
    TEA of one input row (pandas Series). Returns (record, progress message).
    Module-level so it can be used by multiprocessing workers. options: see TEA_DEFAULT_OPTIONS.

    Never raises for infeasible separations: rows with unusable inputs (zero / non-finite solubilities,
    a feed concentration below min_feed_concentration [mol/m3], ...) or a failing calculation get the
    infeasible results (infinite energies, zero recoveries, best_configuration 'none', no reductions)
    and the reason in the 'tea_status' column ('ok' for calculated rows).
    '''
    options = {**TEA_DEFAULT_OPTIONS, **(options or {})}

    # carry all input columns (incl. pair_idx, sample_idx, original sample columns)
    record = row.to_dict()
    concentration = _concentration_membrane(row, options['concentration_membrane'])
    record['concentration_membrane_source'] = concentration[0]
    record['concentration_membrane_used'] = concentration[1]

    status = _tea_input_infeasibility(row)
    if status is None:
        try:
            # numerical warnings (overflow of vanishing concentrations, divisions by zero, ...) of
            # infeasible separations are expected; their results end up as inf / 0 / 'none'
            with np.errstate(all='ignore'):
                status = _ternary_separation_calculation(record, row, cratio_0, cratio_target, separation_type,
                                                         max_reference_concentration, options, concentration[2])
        except Exception as exc:
            status = f'calculation_error: {type(exc).__name__}: {exc}'

    if status != TEA_STATUS_OK:
        _write_infeasible_tea_results(record, status)
        message = ('Sample', idx, 'infeasible:', status)
    else:
        record['tea_status'] = TEA_STATUS_OK
        message = ('Sample',idx,'rejections:',[round(row['solute_rejection_1'],2),round(row['solute_rejection_2'],2)],'Reduction (%):',round(100*record['energy_reduction'],1),'with',record['best_configuration'])
    return record, message


def _ternary_separation_calculation(record, row, cratio_0, cratio_target, separation_type, max_reference_concentration,
                                    options, binary_membrane):
    '''
    Calculation part of _ternary_separation_row: writes the results into record and returns
    TEA_STATUS_OK, or the reason of infeasibility (then record is overwritten by the caller).
    binary_membrane: inputs of the concentration membrane (see _concentration_membrane), None: ternary membrane.
    '''
    min_feed_concentration = options['min_feed_concentration']
    solvent = row['solvent']
    solute_smiles_1 = row['solute_smiles_1']
    solute_smiles_2 = row['solute_smiles_2']
    membrane = row['membrane']
    solvent_smiles = row['solvent_smiles']
    solvent_viscosity = row['solvent_viscosity']
    solvent_density = row['solvent_density']
    extractor_solvent = row['extractor_solvent']
    extractor_solvent_smiles = row['extractor_solvent_smiles']
    permeance = row['permeance']
    solute_diffusivity_1 = row['solute_diffusivity_1']
    solute_diffusivity_2 = row['solute_diffusivity_2']
    solute_density_1 = row['solute_density_1']
    solute_density_2 = row['solute_density_2']
    solute_mw_1 = row['solute_mw_1']
    solute_mw_2 = row['solute_mw_2']
    solute_solubility_1 = row['solute_solubility_1']
    solute_solubility_2 = row['solute_solubility_2']
    solute_extractor_solubility_1 = row['solute_extractor_solubility_1']
    solute_extractor_solubility_2 = row['solute_extractor_solubility_2']
    solute_rejection_1 = row['solute_rejection_1']
    solute_rejection_2 = row['solute_rejection_2']
    similarity = row['similarity']
    similarity_level = row['similarity_level']
    solute_molar_volume_1 = row['solute_molar_volume_1']
    solute_molar_volume_2 = row['solute_molar_volume_2']
    solute_permeance_1 = row['solute_permeance_1']
    solute_permeance_2 = row['solute_permeance_2']

    pm =model.energetics.initiate_separation_parameters_appdata(solvent,permeance,heat_integration_efficiency)

    pm['L'].append(solute_permeance_1)
    pm['L'].append(solute_permeance_2)
    pm['solubility'].append(solute_solubility_1)
    pm['solubility'].append(solute_solubility_2)
    pm['M'].append(solute_mw_1)
    pm['M'].append(solute_mw_2)
    if extractor_solvent == 'Water':
        pm['logPhi_water'].append(np.log10(solute_extractor_solubility_1/solute_solubility_1))
        pm['logPhi_water'].append(np.log10(solute_extractor_solubility_2/solute_solubility_2))
    elif extractor_solvent == 'Heptane':
        pm['logPhi_heptane'].append(np.log10(solute_extractor_solubility_1/solute_solubility_1))
        pm['logPhi_heptane'].append(np.log10(solute_extractor_solubility_2/solute_solubility_2))
    pm['D'].append(solute_diffusivity_1)
    pm['D'].append(solute_diffusivity_2)
    pm['nu'].append(solute_molar_volume_1)
    pm['nu'].append(solute_molar_volume_2)
    pm['R'].append(solute_rejection_1)
    pm['R'].append(solute_rejection_2)        
    if options['concentration_grid'] is not None:
        pm['concentration_grid'] = options['concentration_grid']
    if options['concentration_model'] is not None:
        pm['concentration_model'] = options['concentration_model']
    if options['operation_mode'] is not None:
        pm['operation_mode'] = options['operation_mode']

    # Concentration (binary NF) of solute 1 after the ternary separation: same parameters with the
    # concentration membrane's solvent permeance and solute-1 permeance / rejection
    pm_concentration = None
    if binary_membrane is not None:
        pm_concentration = dict(pm)
        pm_concentration['P'] = binary_membrane['permeance_binary']
        pm_concentration['L'] = [binary_membrane['solute_permeance_binary_1'], pm['L'][1]]
        pm_concentration['R'] = [binary_membrane['solute_rejection_binary_1'], pm['R'][1]]

    reference_solubility = min(0.25*pm['solubility'][0],0.25*pm['solubility'][1], max_reference_concentration)

    if cratio_0 >= 1:
        c0 = reference_solubility
        c1 = c0 / cratio_0
        c0_actual = [c0, c1]
    else:
        c1 = reference_solubility
        c0 = cratio_0 * c1
        c0_actual = [c0, c1]

    # practically insoluble solutes: vanishing (or underflowing) feed concentrations
    if not (min(c0_actual) > 0 and np.isfinite(c0_actual).all()):
        return 'infeasible_input: feed concentration is zero or not finite'
    if reference_solubility < min_feed_concentration:
        return f'infeasible_input: feed concentration below {min_feed_concentration} mol/m3'

    if separation_type == 'solute_separation':
        molar_energies, recoveries, no_of_stages, areas, solv_c, production = model.energetics.solute_separation_energy(c0_actual,cratio_target,pm,target_is_max=False,pm_concentration=pm_concentration)
    elif separation_type == 'impurity_removal':
        molar_energies, recoveries, no_of_stages, areas, solv_c, production = model.energetics.impurity_removal_energy(c0_actual,cratio_target,pm,target_is_max=False,pm_concentration=pm_concentration)
    else:
        raise ValueError(f'Unknown separation type: {separation_type}')

    _write_tea_results(record, molar_energies, recoveries, no_of_stages, areas, solv_c, production)

    # Determine best configuration
    # NaN energies are treated as infeasible so they can never win the comparison
    nf_cpld_energy = molar_energies['nf-cpld']
    ext_cpld_energy = molar_energies['ext-cpld']
    if np.isnan(nf_cpld_energy):
        nf_cpld_energy = float('inf')
    if np.isnan(ext_cpld_energy):
        ext_cpld_energy = float('inf')
    record['lowest_energy'] = nf_cpld_energy  # default, may be overwritten

    if np.isinf(nf_cpld_energy) and np.isinf(ext_cpld_energy):
        record['best_ternary'] = 'none'
        record['best_configuration'] = 'none'
    elif nf_cpld_energy < ext_cpld_energy:
        record['best_ternary'] = 'nanofiltration'
        record['lowest_energy'] = nf_cpld_energy
        novel_nf_molar_energy_demand = record['nf_coupled_nf_energy']
        novel_eva_molar_energy_demand = record['nf_coupled_evap_energy']
        novel_recovery = record['nf_coupled_recovery']

        if is_equal(nf_cpld_energy, molar_energies['nf-cpld (ternary)']):
            record['best_configuration'] = 'nanofiltration-none'
        elif is_equal(nf_cpld_energy, molar_energies['nf-nf']):
            record['best_configuration'] = 'nanofiltration-nanofiltration'
        elif is_equal(nf_cpld_energy, molar_energies['nf-eva']):
            record['best_configuration'] = 'nanofiltration-evaporation'
        elif nf_cpld_energy < molar_energies['nf-nf'] and nf_cpld_energy < molar_energies['nf-eva']:
            record['best_configuration'] = 'nanofiltration-coupled'
        elif (np.isnan(molar_energies['nf-nf']) or np.isnan(molar_energies['nf-eva'])) and not np.isnan(nf_cpld_energy):
            record['best_configuration'] = 'nanofiltration-coupled'
        else:
            record['best_configuration'] = 'none'
    else:
        record['best_ternary'] = 'extraction'
        record['lowest_energy'] = ext_cpld_energy
        novel_nf_molar_energy_demand = record['ext_coupled_nf_energy']
        novel_eva_molar_energy_demand = record['ext_coupled_evap_energy']
        novel_recovery = record['ext_coupled_recovery']

        if is_equal(ext_cpld_energy, 0.0):
            record['best_configuration'] = 'extraction-none'
        elif is_equal(ext_cpld_energy, molar_energies['ext-nf']):
            record['best_configuration'] = 'extraction-nanofiltration'
        elif is_equal(ext_cpld_energy, molar_energies['ext-eva']):
            record['best_configuration'] = 'extraction-evaporation'
        elif ext_cpld_energy < molar_energies['ext-nf'] and ext_cpld_energy < molar_energies['ext-eva']:
            record['best_configuration'] = 'extraction-coupled'
        elif (np.isnan(molar_energies['ext-nf']) or np.isnan(molar_energies['ext-eva'])) and not np.isnan(ext_cpld_energy):
            record['best_configuration'] = 'extraction-coupled'
        else:
            record['best_configuration'] = 'none'

    # Production rate / membrane area of the best route
    best_production = {'nanofiltration': production['nf-cpld'],
                       'extraction': production['ext-cpld']}.get(record['best_ternary'],
                                                                  model.energetics._infeasible_production())
    _write_best_production(record, best_production)

    # Energy reduction
    record['energy_reduction'] = reduction_calculation(molar_energies['ext-eva'], record['lowest_energy'])

    if record['best_configuration'] == 'none':
        for key in electricity_kg_co2_eq.keys():
            record[key + '_gwp_reduction'] = 0.0
        for key in electricity_usd.keys():
            record[key + '_cost_reduction'] = 0.0
    else:
        # Sustainability in 4 countries; membrane share per mol product from the production rate of the
        # best route (specific area = membrane area / production rate, operation-mode dependent)
        membrane_co2eq_per_mol_product = model.energetics.membrane_specific_cost(co2eq_membrane, record['specific_membrane_area'], membrane_lifetime)
        membrane_cost_per_mol_product = model.energetics.membrane_specific_cost(cost_membrane, record['specific_membrane_area'], membrane_lifetime)

        for key in electricity_kg_co2_eq.keys():
            reference_co2 = (heat_kg_co2_eq[key] / 3.6e6) * molar_energies['ext-eva']
            novel_co2 = (electricity_kg_co2_eq[key] / 3.6e6) * novel_nf_molar_energy_demand + (heat_kg_co2_eq[key] / 3.6e6) * novel_eva_molar_energy_demand + membrane_co2eq_per_mol_product
            co2eq_reduction = reduction_calculation(reference_co2, novel_co2)

            record[key + '_gwp_reduction'] = co2eq_reduction  # kgCO2eq / mol product

        for key in electricity_usd.keys():
            reference_cost = (heat_usd[key] / 3.6e6) * molar_energies['ext-eva']
            novel_cost = (electricity_usd[key] / 3.6e6) * novel_nf_molar_energy_demand + (heat_usd[key] / 3.6e6) * novel_eva_molar_energy_demand + membrane_cost_per_mol_product
            cost_reduction = reduction_calculation(reference_cost, novel_cost)

            record[key + '_cost_reduction'] = cost_reduction  # USD / mol product

    return TEA_STATUS_OK



def _ternary_separation_row_star(task):
    return _ternary_separation_row(*task)


def ternary_separation_set(csv_path, results_path, cratio_0, cratio_target, separation_type, max_reference_concentration = 10, n_processes = 1, chunksize = 4,
                           min_feed_concentration = 0.0, concentration_membrane = 'binary', concentration_grid = None,
                           concentration_model = None, operation_mode = None):
    '''
    TEA of every row of csv_path (a csv path or a DataFrame); results (all input columns + results)
    are returned and, if results_path is given, written to results_path.
    n_processes > 1 distributes the rows over a process pool; output order and values are the
    same as with n_processes = 1.
    Infeasible rows do not stop the run: they get the infeasible results and the reason in the
    'tea_status' column (see _ternary_separation_row). min_feed_concentration [mol/m3]: rows whose
    feed concentration is lower are treated as infeasible (0 = only zero concentrations).
    concentration_membrane, concentration_grid, concentration_model: see TEA_DEFAULT_OPTIONS
    (the used concentration membrane is written to 'concentration_membrane_used' / '_source').
    '''
    options = {'min_feed_concentration': min_feed_concentration, 'concentration_membrane': concentration_membrane,
               'concentration_grid': concentration_grid, 'concentration_model': concentration_model,
               'operation_mode': operation_mode}
    input_df = csv_path if isinstance(csv_path, pd.DataFrame) else pd.read_csv(csv_path)

    tasks = [(idx, row, cratio_0, cratio_target, separation_type, max_reference_concentration, options)
             for idx, row in input_df.iterrows()]

    records = []
    if n_processes is None or n_processes <= 1:
        results = map(_ternary_separation_row_star, tasks)
        for record, message in results:
            records.append(record)
            print(*message)
    else:
        import multiprocessing
        with multiprocessing.Pool(n_processes) as pool:
            for record, message in pool.imap(_ternary_separation_row_star, tasks, chunksize=chunksize):
                records.append(record)
                print(*message)

    results_df = pd.DataFrame(records)
    if 'tea_status' in results_df:
        n_infeasible = int((results_df['tea_status'] != TEA_STATUS_OK).sum())
        if n_infeasible:
            # group the reasons without the (row-specific) exception messages
            reasons = results_df.loc[results_df['tea_status'] != TEA_STATUS_OK, 'tea_status'].str.split(':').str[:2].str.join(':')
            print(f'{n_infeasible} / {len(results_df)} rows infeasible (handled):')
            print(reasons.value_counts().to_string())
    if results_path is not None:
        results_df.to_csv(results_path, index=False)
    return results_df


def solute_concentration_calculations(separation_name,c0,ctarget,heat_integration_efficiency,no_of_samples,sol,mem,max_target,mass_concentration=True):
    '''
    0 target concentration = No target: if True -> concentration will be calculated until 95% of solubility
    '''
    if ctarget == 0:
        no_target = True
    else:
        no_target = False

    kde, scaler = model.distribution_modeling.load_scaler_and_kde('distribution_models/'+sol+'_'+mem)
    samples_unscaled, samples = model.distribution_modeling.kde_sampling(kde, scaler, no_of_samples)
    main_df = pd.read_csv('data/nf10k_processed_energy_data.csv')

    permeance = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['permeance'].mean() * 1e-8 * (1/3600) # SI

    solvent_col = [sol] * no_of_samples
    membrane_col = [mem] * no_of_samples
    
    res_df = pd.DataFrame(membrane_col,columns=['membrane'])
    res_df['solvent'] = solvent_col

    nf_energy = np.ones(no_of_samples)
    evap_energy = np.ones(no_of_samples)
    coupled_energy = np.ones(no_of_samples)
    coupled_nf_energy = np.ones(no_of_samples)
    coupled_evap_energy = np.ones(no_of_samples)
    nf_recovery = np.ones(no_of_samples)
    nf_no_stages = np.ones(no_of_samples)
    nf_total_area = np.ones(no_of_samples)
    coupled_recovery = np.ones(no_of_samples)
    coupled_no_stages = np.ones(no_of_samples)
    coupled_total_area = np.ones(no_of_samples)

    solute_permeance = np.zeros(no_of_samples)
    solubility = np.zeros(no_of_samples)
    solute_molar_mass = np.zeros(no_of_samples)
    solute_logPhi_water = np.zeros(no_of_samples)
    solute_logPhi_heptane = np.zeros(no_of_samples)
    solute_diffusivity = np.zeros(no_of_samples)
    solute_molar_volume = np.zeros(no_of_samples)
    solute_calculated_rejection = np.zeros(no_of_samples)

    best_configuration = []
    energy_reduction = np.ones(no_of_samples) # E win for coupled config over evap
    coupled_shift_concentration = np.ones(no_of_samples)

    for idx in range(no_of_samples):
        sample = samples_unscaled[idx,:]
        solute_samples = [sample]
        pm = model.energetics.initiate_separation_parameters('solute_concentration',sol,permeance,heat_integration_efficiency,solute_samples)

        solute_permeance[idx] = pm['L'][0]
        solubility[idx] = pm['solubility'][0]
        solute_molar_mass[idx] = pm['M'][0]
        solute_logPhi_water[idx] = pm['logPhi_water'][0]
        solute_logPhi_heptane[idx] = pm['logPhi_heptane'][0]
        solute_diffusivity[idx] = pm['D'][0]
        solute_molar_volume[idx] = pm['nu'][0]
        solute_calculated_rejection[idx] = pm['R'][0]

        if mass_concentration:
            c0_actual = c0 / pm['M'][0]
            ctarget_actual = ctarget / pm['M'][0]
        else:
            c0_actual = c0
            ctarget_actual = ctarget         

        if (pm['solubility'][0]*0.95 < ctarget_actual and no_target == False) or no_target:
            ctarget_actual = pm['solubility'][0] * 0.95

        if pm['solubility'][0]*0.95 < c0_actual:
            c0_actual = pm['solubility'][0] * 0.95
        
        if mass_concentration and ctarget_actual * pm['M'][0] > max_target:
            ctarget_actual = max_target / pm['M'][0]
        elif mass_concentration == False and ctarget_actual > max_target:
            ctarget_actual = max_target

        # Do calculations
        if pm['R'][0] >= 0:
            sample_nf_energy, sample_nf_recovery, sample_nf_total_area, sample_nf_no_stages, _ = model.energetics.targeted_binary_retentate_nf_cascade(c0_actual,ctarget_actual,pm)
        else:
            sample_nf_energy, sample_nf_recovery, sample_nf_total_area, sample_nf_no_stages, _ = model.energetics.targeted_binary_permeate_nf_cascade(c0_actual,ctarget_actual,pm)

        sample_evap_energy = model.energetics.evaporation_energy(c0_actual,ctarget_actual,pm)

        sample_coupled_energy, sample_coupled_recovery, sample_coupled_total_area, sample_coupled_shift_concentration, sample_coupled_nf_energy, sample_coupled_evap_energy, sample_coupled_no_stages = model.energetics.coupled_binary_energy(c0_actual,ctarget_actual,pm)

        nf_energy[idx] = sample_nf_energy
        evap_energy[idx] = sample_evap_energy
        coupled_energy[idx] = sample_coupled_energy
        coupled_nf_energy[idx] = sample_coupled_nf_energy
        coupled_evap_energy[idx] = sample_coupled_evap_energy

        nf_recovery[idx] = sample_nf_recovery
        nf_no_stages[idx] = sample_nf_no_stages
        nf_total_area[idx] = sample_nf_total_area
        coupled_recovery[idx] = sample_coupled_recovery
        coupled_no_stages[idx] = sample_coupled_no_stages
        coupled_total_area[idx] = sample_coupled_total_area

        if sample_coupled_energy == min(sample_coupled_energy,sample_evap_energy,sample_nf_energy) and sample_coupled_energy != sample_evap_energy and sample_coupled_energy != sample_nf_energy:
            best_configuration.append('coupled')
        elif sample_evap_energy == min(sample_coupled_energy,sample_evap_energy,sample_nf_energy):
            best_configuration.append('evaporation')
        elif sample_nf_energy == min(sample_coupled_energy,sample_evap_energy,sample_nf_energy):
            best_configuration.append('nanofiltration')
        else:
            best_configuration.append('nan')


        energy_reduction[idx] = reduction_calculation(sample_evap_energy,sample_coupled_energy)

        if mass_concentration:
            coupled_shift_concentration[idx] = sample_coupled_shift_concentration * pm['M'][0]
        else:
            coupled_shift_concentration[idx] = sample_coupled_shift_concentration

        print('Sample ',idx,' (solubility: ',round(pm['solubility'][0]* pm['M'][0] ,2),' g/L, rejection: ',round(pm['R'][0],2),', permeance: ',pm['L'][0],' molar volume: ',pm['nu'][0],') with target ',round(ctarget_actual * pm['M'][0],2),' g/L, reduction (%): ',100*energy_reduction[idx])
    
    res_df['solute_permeance'] = solute_permeance
    res_df['solubility'] = solubility
    res_df['solute_molar_mass'] = solute_molar_mass
    res_df['solute_logPhi_water'] = solute_logPhi_water
    res_df['solute_logPhi_heptane'] = solute_logPhi_heptane
    res_df['solute_diffusivity'] = solute_diffusivity
    res_df['solute_molar_volume'] = solute_molar_volume
    res_df['solute_calculated_rejection'] = solute_calculated_rejection    
    
    res_df['nf_energy'] = nf_energy
    res_df['evap_energy'] = evap_energy
    res_df['coupled_energy'] = coupled_energy
    res_df['coupled_nf_energy'] = coupled_nf_energy
    res_df['coupled_evap_energy'] = coupled_evap_energy
    res_df['nf_recovery'] = nf_recovery
    res_df['nf_no_stages'] = nf_no_stages
    res_df['nf_total_area'] = nf_total_area
    res_df['coupled_recovery'] = coupled_recovery
    res_df['coupled_no_stages'] = coupled_no_stages
    res_df['coupled_total_area'] = coupled_total_area
    res_df['best_configuration'] = best_configuration
    res_df['coupled_shift_concentration'] = coupled_shift_concentration
    res_df['energy_reduction'] = energy_reduction    

    file_path = 'results/solute_concentration/'+separation_name+'_'+sol+'_'+mem+'.csv'
    res_df.to_csv(file_path)
    c = (sol,mem)
    model.energetics.binary_techno_data_processing(c,file_path)



def solvent_recovery_calculations(separation_name,c0,ctarget,heat_integration_efficiency,no_of_samples,sol,mem,max_initial,mass_concentration=True):
    '''
    c0 = 0: No initial: if True -> solvent recovery will be calculated from 95% of solubility
    '''
    if c0 == 0:
        no_initial = True
    else:
        no_initial = False

    kde, scaler = model.distribution_modeling.load_scaler_and_kde('distribution_models/'+sol+'_'+mem)
    samples_unscaled, samples = model.distribution_modeling.kde_sampling(kde, scaler, no_of_samples)
    main_df = pd.read_csv('data/nf10k_processed_energy_data.csv')

    permeance = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['permeance'].mean() * 1e-8 * (1/3600) # SI

    solvent_col = [sol] * no_of_samples
    membrane_col = [mem] * no_of_samples
    
    res_df = pd.DataFrame(membrane_col,columns=['membrane'])
    res_df['solvent'] = solvent_col

    nf_energy = np.ones(no_of_samples)
    evap_energy = np.ones(no_of_samples)

    nf_recovery = np.ones(no_of_samples)
    nf_no_stages = np.ones(no_of_samples)
    nf_total_area = np.ones(no_of_samples)

    solute_permeance = np.zeros(no_of_samples)
    solubility = np.zeros(no_of_samples)
    solute_molar_mass = np.zeros(no_of_samples)
    solute_logPhi_water = np.zeros(no_of_samples)
    solute_logPhi_heptane = np.zeros(no_of_samples)
    solute_diffusivity = np.zeros(no_of_samples)
    solute_molar_volume = np.zeros(no_of_samples)
    solute_calculated_rejection = np.zeros(no_of_samples)

    best_configuration = []
    energy_reduction = np.ones(no_of_samples) # E win for coupled config over evap

    for idx in range(no_of_samples):
        sample = samples_unscaled[idx,:]
        solute_samples = [sample]
        pm = model.energetics.initiate_separation_parameters('solvent_recovery',sol,permeance,heat_integration_efficiency,solute_samples)

        solute_permeance[idx] = pm['L'][0]
        solubility[idx] = pm['solubility'][0]
        solute_molar_mass[idx] = pm['M'][0]
        solute_logPhi_water[idx] = pm['logPhi_water'][0]
        solute_logPhi_heptane[idx] = pm['logPhi_heptane'][0]
        solute_diffusivity[idx] = pm['D'][0]
        solute_molar_volume[idx] = pm['nu'][0]
        solute_calculated_rejection[idx] = pm['R'][0]

        if mass_concentration:
            c0_actual = c0 / pm['M'][0]
            ctarget_actual = ctarget / pm['M'][0]
        else:
            c0_actual = c0
            ctarget_actual = ctarget       

        if (pm['solubility'][0]*0.95 < c0_actual and no_initial == False) or no_initial:
            c0_actual = pm['solubility'][0] * 0.95

        if pm['solubility'][0]*0.95 < ctarget_actual:
            ctarget_actual = pm['solubility'][0] * 0.95
    
        if mass_concentration and c0_actual * pm['M'][0] > max_initial:
            c0_actual = max_initial / pm['M'][0]
        elif mass_concentration == False and c0_actual > max_initial:
            c0_actual = max_initial

        # Do calculations
        if pm['R'][0] >= 0:
            sample_nf_energy, sample_nf_recovery, sample_nf_total_area, sample_nf_no_stages, _ = model.energetics.targeted_binary_permeate_nf_cascade(c0_actual,ctarget_actual,pm)
        else:
            sample_nf_energy, sample_nf_recovery, sample_nf_total_area, sample_nf_no_stages, _ = model.energetics.targeted_binary_retentate_nf_cascade(c0_actual,ctarget_actual,pm)

        sample_evap_energy = model.energetics.evaporation_energy(c0_actual,ctarget_actual,pm)

        nf_energy[idx] = sample_nf_energy
        evap_energy[idx] = sample_evap_energy

        nf_recovery[idx] = sample_nf_recovery
        nf_no_stages[idx] = sample_nf_no_stages
        nf_total_area[idx] = sample_nf_total_area

        if sample_evap_energy == min(sample_evap_energy,sample_nf_energy):
            best_configuration.append('evaporation')
        elif sample_nf_energy == min(sample_evap_energy,sample_nf_energy):
            best_configuration.append('nanofiltration')


        energy_reduction[idx] = reduction_calculation(sample_evap_energy,sample_nf_energy)

        print('Sample ',idx,' (solubility: ',round(pm['solubility'][0]* pm['M'][0] ,2),' g/L, rejection: ',round(pm['R'][0]* pm['M'][0] ,2),' ) with feed ',round(c0_actual * pm['M'][0],2),' g/L, reduction (%): ',100*energy_reduction[idx])
    
    res_df['solute_permeance'] = solute_permeance
    res_df['solubility'] = solubility
    res_df['solute_molar_mass'] = solute_molar_mass
    res_df['solute_logPhi_water'] = solute_logPhi_water
    res_df['solute_logPhi_heptane'] = solute_logPhi_heptane
    res_df['solute_diffusivity'] = solute_diffusivity
    res_df['solute_molar_volume'] = solute_molar_volume
    res_df['solute_calculated_rejection'] = solute_calculated_rejection    

    res_df['nf_energy'] = nf_energy
    res_df['evap_energy'] = evap_energy
    res_df['nf_recovery'] = nf_recovery
    res_df['nf_no_stages'] = nf_no_stages
    res_df['nf_total_area'] = nf_total_area
    res_df['best_configuration'] = best_configuration
    res_df['energy_reduction'] = energy_reduction    

    file_path = 'results/solvent_recovery/'+separation_name+'_'+sol+'_'+mem+'.csv'
    res_df.to_csv(file_path)
    c = (sol,mem)
    model.energetics.binary_techno_data_processing(c,file_path)


def ternary_separation_calculations(separation_name,separation_type,total_c0,cratio_0,cratio_target,heat_integration_efficiency,no_of_samples,sol,mem,max_reference_concentration,mass_concentration=True):
    '''
    Ratios are molar, 0/1
    total_c0 can be mass concentration
    '''
    if total_c0 == 0:
        no_initial = True
    else:
        no_initial = False

    kde, scaler = model.distribution_modeling.load_scaler_and_kde('distribution_models/'+sol+'_'+mem)
    samples_unscaled_1, samples_1 = model.distribution_modeling.kde_sampling(kde, scaler, no_of_samples)
    samples_unscaled_2, samples_2 = model.distribution_modeling.kde_sampling(kde, scaler, no_of_samples)
    main_df = pd.read_csv('data/nf10k_processed_energy_data.csv')

    permeance = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['permeance'].mean() * 1e-8 * (1/3600) # SI

    solvent_col = [sol] * no_of_samples
    membrane_col = [mem] * no_of_samples
    
    res_df = pd.DataFrame(membrane_col,columns=['membrane'])
    res_df['solvent'] = solvent_col

    s1_solute_permeance = np.zeros(no_of_samples)
    s1_solubility = np.zeros(no_of_samples)
    s1_solute_molar_mass = np.zeros(no_of_samples)
    s1_solute_logPhi_water = np.zeros(no_of_samples)
    s1_solute_logPhi_heptane = np.zeros(no_of_samples)
    s1_solute_diffusivity = np.zeros(no_of_samples)
    s1_solute_molar_volume = np.zeros(no_of_samples)
    s1_solute_calculated_rejection = np.zeros(no_of_samples)

    s2_solute_permeance = np.zeros(no_of_samples)
    s2_solubility = np.zeros(no_of_samples)
    s2_solute_molar_mass = np.zeros(no_of_samples)
    s2_solute_logPhi_water = np.zeros(no_of_samples)
    s2_solute_logPhi_heptane = np.zeros(no_of_samples)
    s2_solute_diffusivity = np.zeros(no_of_samples)
    s2_solute_molar_volume = np.zeros(no_of_samples)
    s2_solute_calculated_rejection = np.zeros(no_of_samples)

    nf_ternary_energy = np.ones(no_of_samples)
    nf_nf_energy = np.ones(no_of_samples)
    nf_nf_ternary_energy = np.ones(no_of_samples)
    nf_evap_energy = np.ones(no_of_samples)
    nf_coupled_energy = np.ones(no_of_samples)
    nf_coupled_ternary_energy = np.ones(no_of_samples)
    nf_coupled_nf_energy = np.ones(no_of_samples)
    nf_coupled_evap_energy = np.ones(no_of_samples)

    ext_nf_energy = np.ones(no_of_samples)
    ext_evap_energy = np.ones(no_of_samples)
    ext_coupled_energy = np.ones(no_of_samples)
    ext_coupled_nf_energy = np.ones(no_of_samples)
    ext_coupled_evap_energy = np.ones(no_of_samples)

    nf_nf_recovery = np.ones(no_of_samples)
    nf_nf_no_stages = np.ones(no_of_samples)
    nf_nf_total_area = np.ones(no_of_samples)
    nf_evap_recovery = np.ones(no_of_samples)
    nf_evap_no_stages = np.ones(no_of_samples)
    nf_evap_total_area = np.ones(no_of_samples)
    nf_coupled_recovery = np.ones(no_of_samples)
    nf_coupled_no_stages = np.ones(no_of_samples)
    nf_coupled_total_area = np.ones(no_of_samples)

    ext_nf_recovery = np.ones(no_of_samples)
    ext_nf_no_stages = np.ones(no_of_samples)
    ext_nf_total_area = np.ones(no_of_samples)
    ext_evap_recovery = np.ones(no_of_samples)
    ext_evap_no_stages = np.ones(no_of_samples)
    ext_evap_total_area = np.ones(no_of_samples)
    ext_coupled_recovery = np.ones(no_of_samples)
    ext_coupled_no_stages = np.ones(no_of_samples)
    ext_coupled_total_area = np.ones(no_of_samples)

    best_ternary = []
    best_configuration = []
    energy_reduction = np.ones(no_of_samples) # E win for coupled config over evap
    production_columns = {}  # production rate [mol/h], specific area [m2 h/mol], binary utilization

    for idx in range(no_of_samples):
        sample_1 = samples_unscaled_1[idx,:]
        sample_2 = samples_unscaled_2[idx,:]
        solute_samples = [sample_1,sample_2]
        pm = model.energetics.initiate_separation_parameters(separation_type,sol,permeance,heat_integration_efficiency,solute_samples)

        s1_solute_permeance[idx] = pm['L'][0]
        s1_solubility[idx] = pm['solubility'][0]
        s1_solute_molar_mass[idx] = pm['M'][0]
        s1_solute_logPhi_water[idx] = pm['logPhi_water'][0]
        s1_solute_logPhi_heptane[idx] = pm['logPhi_heptane'][0]
        s1_solute_diffusivity[idx] = pm['D'][0]
        s1_solute_molar_volume[idx] = pm['nu'][0]
        s1_solute_calculated_rejection[idx] = pm['R'][0]
    
        s2_solute_permeance[idx] = pm['L'][1]
        s2_solubility[idx] = pm['solubility'][1]
        s2_solute_molar_mass[idx] = pm['M'][1]
        s2_solute_logPhi_water[idx] = pm['logPhi_water'][1]
        s2_solute_logPhi_heptane[idx] = pm['logPhi_heptane'][1]
        s2_solute_diffusivity[idx] = pm['D'][1]
        s2_solute_molar_volume[idx] = pm['nu'][1]
        s2_solute_calculated_rejection[idx] = pm['R'][1]

        if no_initial == False:
            if mass_concentration:
                c1 = total_c0*(1/(pm['M'][1]+pm['M'][0]*cratio_0))
                c0 = cratio_0 * c1
                c0_actual = [c0, c1]

            else:
                c1 = total_c0*(1/(1+cratio_0))
                c0 = cratio_0 * c1
                c0_actual = [c0, c1]
            
            solubility_ratio_0 = c0 / pm['solubility'][0]
            solubility_ratio_1 = c1 / pm['solubility'][1]
            
            if solubility_ratio_0 <= 0.95 and solubility_ratio_1 <= 0.95:
                c0_actual = c0_actual
            elif solubility_ratio_0 > 0.95 and solubility_ratio_1 <= 0.95:
                c0 = pm['solubility'][0] * 0.95
                c1 = c0 / cratio_0
                c0_actual = [c0, c1]
            elif solubility_ratio_0 <= 0.95 and solubility_ratio_1 > 0.95:
                c1 = pm['solubility'][1] * 0.95
                c0 = cratio_0 * c1
                c0_actual = [c0, c1]
            elif solubility_ratio_0 > 0.95 and solubility_ratio_1 > 0.95 and solubility_ratio_0 > solubility_ratio_1:
                c0 = pm['solubility'][0] * 0.95
                c1 = c0 / cratio_0
                c0_actual = [c0, c1]
            elif solubility_ratio_0 > 0.95 and solubility_ratio_1 > 0.95 and solubility_ratio_1 > solubility_ratio_0:          
                c1 = pm['solubility'][1] * 0.95
                c0 = cratio_0 * c1
                c0_actual = [c0, c1]
        else:
            if mass_concentration:
                reference_solubility = min(0.25*pm['solubility'][0],0.25*pm['solubility'][1],max_reference_concentration / pm['M'][0], max_reference_concentration / pm['M'][1])
            else:
                reference_solubility = min(0.25*pm['solubility'][0],0.25*pm['solubility'][1],max_reference_concentration)
                
            if cratio_0 >= 1:
                c0 = reference_solubility
                c1 = c0 / cratio_0
                c0_actual = [c0, c1]
            else:
                c1 = reference_solubility
                c0 = cratio_0 * c1
                c0_actual = [c0, c1]               


        # Do calculations
        # print('Sample',idx,'rejections:',[round(pm['R'][0],2),round(pm['R'][1],2)],'logPhi(aq):',[round(pm['logPhi_water'][0],2),round(pm['logPhi_water'][1],2)],'logPhi(hep):',[round(pm['logPhi_heptane'][0],2),round(pm['logPhi_heptane'][1],2)],'diff: ',pm['D'],'solu',pm['solubility'])
        # print('Molar vol',pm['nu'],'Molar mass',pm['M'])
        # print('From',[round(c0_actual[0] * pm['M'][0],2),round(c0_actual[1] * pm['M'][1],2)],' g/L')

        if separation_type == 'solute_separation':
            molar_energies, recoveries, no_of_stages, areas, _, production = model.energetics.solute_separation_energy(c0_actual,cratio_target,pm,target_is_max=False)
        elif separation_type == 'impurity_removal':
            molar_energies, recoveries, no_of_stages, areas, _, production = model.energetics.impurity_removal_energy(c0_actual,cratio_target,pm,target_is_max=False)
        for route, col in (('nf-cpld', 'nf_coupled'), ('ext-cpld', 'ext_coupled')):
            production_columns.setdefault(col + '_production_rate', []).append(production[route]['rate'])
            production_columns.setdefault(col + '_specific_area', []).append(production[route]['specific_area'])
            production_columns.setdefault(col + '_binary_utilization', []).append(production[route]['binary_utilization'])

        nf_ternary_energy[idx] = molar_energies['nf_ternary']
        nf_nf_energy[idx] = molar_energies['nf-nf']
        nf_nf_ternary_energy[idx] = molar_energies['nf-nf (ternary)']
        nf_evap_energy[idx] = molar_energies['nf-eva']
        nf_coupled_energy[idx] = molar_energies['nf-cpld']
        nf_coupled_ternary_energy[idx] = molar_energies['nf-cpld (ternary)']
        nf_coupled_nf_energy[idx] = molar_energies['nf-cpld (nf)']
        nf_coupled_evap_energy[idx] = molar_energies['nf-cpld (eva)']
    
        ext_nf_energy[idx] = molar_energies['ext-nf']
        ext_evap_energy[idx] = molar_energies['ext-eva']
        ext_coupled_energy[idx] = molar_energies['ext-cpld']
        ext_coupled_nf_energy[idx] = molar_energies['ext-cpld (nf)']
        ext_coupled_evap_energy[idx] = molar_energies['ext-cpld (eva)']

        nf_nf_recovery[idx] = recoveries['nf-nf']
        nf_nf_no_stages[idx] = no_of_stages['nf-nf']
        nf_nf_total_area[idx] = areas['nf-nf']
        nf_evap_recovery[idx] = recoveries['nf-eva']
        nf_evap_no_stages[idx] = no_of_stages['nf-eva']
        nf_evap_total_area[idx] = areas['nf-eva']
        nf_coupled_recovery[idx] = recoveries['nf-cpld']
        nf_coupled_no_stages[idx] = no_of_stages['nf-cpld']
        nf_coupled_total_area[idx] = areas['nf-cpld']

        ext_nf_recovery[idx] = recoveries['ext-nf']
        ext_nf_no_stages[idx] = no_of_stages['ext-nf']
        ext_nf_total_area[idx] = areas['ext-nf']
        ext_evap_recovery[idx] = recoveries['ext-eva']
        ext_evap_no_stages[idx] = no_of_stages['ext-eva']
        ext_evap_total_area[idx] = areas['ext-eva']
        ext_coupled_recovery[idx] = recoveries['ext-cpld']
        ext_coupled_no_stages[idx] = no_of_stages['ext-cpld']
        ext_coupled_total_area[idx] = areas['ext-cpld']

        lowest_energy = molar_energies['nf-cpld']
        if molar_energies['nf-cpld'] == float('inf') and molar_energies['ext-cpld'] == float('inf'):
            best_ternary.append('none')
            best_configuration.append('none')
        elif molar_energies['nf-cpld'] == float('nan') and molar_energies['ext-cpld'] == float('nan'):
            best_ternary.append('none')
            best_configuration.append('none')            
        elif molar_energies['nf-cpld'] < molar_energies['ext-cpld']:
            best_ternary.append('nanofiltration')
            if is_equal(molar_energies['nf-cpld'],molar_energies['nf-cpld (ternary)']):
                best_configuration.append('nanofiltration-none')
            elif is_equal(molar_energies['nf-cpld'],molar_energies['nf-nf']):
                best_configuration.append('nanofiltration-nanofiltration')
            elif is_equal(molar_energies['nf-cpld'],molar_energies['nf-eva']):
                best_configuration.append('nanofiltration-evaporation')
            elif molar_energies['nf-cpld'] < molar_energies['nf-nf'] and molar_energies['nf-cpld'] < molar_energies['nf-eva']:
                best_configuration.append('nanofiltration-coupled')
            elif (np.isnan(molar_energies['nf-nf']) or np.isnan(molar_energies['nf-eva'])) and not np.isnan(molar_energies['nf-cpld']):
                best_configuration.append('nanofiltration-coupled')
            else:
                best_configuration.append('none')
        else:
            best_ternary.append('extraction')
            lowest_energy = molar_energies['ext-cpld']
            if is_equal(molar_energies['ext-cpld'],0.0):
                best_configuration.append('extraction-none')
            elif is_equal(molar_energies['ext-cpld'],molar_energies['ext-nf']):
                best_configuration.append('extraction-nanofiltration')
            elif is_equal(molar_energies['ext-cpld'],molar_energies['ext-eva']):
                best_configuration.append('extraction-evaporation')
            elif molar_energies['ext-cpld'] < molar_energies['ext-nf'] and molar_energies['ext-cpld'] < molar_energies['ext-eva']:
                best_configuration.append('extraction-coupled')
            elif (np.isnan(molar_energies['ext-nf']) or np.isnan(molar_energies['ext-eva'])) and not np.isnan(molar_energies['ext-cpld']):
                best_configuration.append('extraction-coupled')
            else:
                best_configuration.append('none')

        energy_reduction[idx] = reduction_calculation(molar_energies['ext-eva'],lowest_energy)

        # print('NF-EVA, NF-NF, NF-CPLD: ',molar_energies['nf-eva'],molar_energies['nf-nf'],molar_energies['nf-cpld'])
        # print('EXT-EVA, EXT-NF, EXT-CPLD: ',molar_energies['ext-eva'],molar_energies['ext-nf'],molar_energies['ext-cpld'])
        # print('Reduction (%):',round(100*energy_reduction[idx],1),'with',best_configuration[-1])
        # print()
        print('Sample',idx,'rejections:',[round(pm['R'][0],2),round(pm['R'][1],2)],'logPhi(aq):',[round(pm['logPhi_water'][0],2),round(pm['logPhi_water'][1],2)],'logPhi(hep):',[round(pm['logPhi_heptane'][0],2),round(pm['logPhi_heptane'][1],2)],'Reduction (%):',round(100*energy_reduction[idx],1),'with',best_configuration[-1])

    res_df['solute1_solute_permeance'] = s1_solute_permeance
    res_df['solute1_solubility'] = s1_solubility
    res_df['solute1_solute_molar_mass'] = s1_solute_molar_mass
    res_df['solute1_solute_logPhi_water'] = s1_solute_logPhi_water
    res_df['solute1_solute_logPhi_heptane'] = s1_solute_logPhi_heptane
    res_df['solute1_solute_diffusivity'] = s1_solute_diffusivity
    res_df['solute1_solute_molar_volume'] = s1_solute_molar_volume
    res_df['solute1_solute_calculated_rejection'] = s1_solute_calculated_rejection

    res_df['solute2_solute_permeance'] = s2_solute_permeance
    res_df['solute2_solubility'] = s2_solubility
    res_df['solute2_solute_molar_mass'] = s2_solute_molar_mass
    res_df['solute2_solute_logPhi_water'] = s2_solute_logPhi_water
    res_df['solute2_solute_logPhi_heptane'] = s2_solute_logPhi_heptane
    res_df['solute2_solute_diffusivity'] = s2_solute_diffusivity
    res_df['solute2_solute_molar_volume'] = s2_solute_molar_volume
    res_df['solute2_solute_calculated_rejection'] = s2_solute_calculated_rejection  
    
    res_df['nf_nf_energy'] = nf_nf_energy
    res_df['nf_ternary_energy'] = nf_ternary_energy
    res_df['nf_nf_ternary_energy'] = nf_nf_ternary_energy
    res_df['nf_evap_energy'] = nf_evap_energy
    res_df['nf_coupled_energy'] = nf_coupled_energy
    res_df['nf_coupled_ternary_energy'] = nf_coupled_ternary_energy
    res_df['nf_coupled_nf_energy'] = nf_coupled_nf_energy
    res_df['nf_coupled_evap_energy'] = nf_coupled_evap_energy

    res_df['ext_nf_energy'] = ext_nf_energy
    res_df['ext_evap_energy'] = ext_evap_energy
    res_df['ext_coupled_energy'] = ext_coupled_energy
    res_df['ext_coupled_nf_energy'] = ext_coupled_nf_energy
    res_df['ext_coupled_evap_energy'] = ext_coupled_evap_energy

    res_df['nf_nf_recovery'] = nf_nf_recovery
    res_df['nf_nf_no_stages'] = nf_nf_no_stages
    res_df['nf_nf_total_area'] = nf_nf_total_area
    res_df['nf_evap_recovery'] = nf_evap_recovery
    res_df['nf_evap_no_stages'] = nf_evap_no_stages
    res_df['nf_evap_total_area'] = nf_evap_total_area
    res_df['nf_coupled_recovery'] = nf_coupled_recovery
    res_df['nf_coupled_no_stages'] = nf_coupled_no_stages
    res_df['nf_coupled_total_area'] = nf_coupled_total_area

    res_df['ext_nf_recovery'] = ext_nf_recovery
    res_df['ext_nf_no_stages'] = ext_nf_no_stages
    res_df['ext_nf_total_area'] = ext_nf_total_area
    res_df['ext_evap_recovery'] = ext_evap_recovery
    res_df['ext_evap_no_stages'] = ext_evap_no_stages
    res_df['ext_evap_total_area'] = ext_evap_total_area
    res_df['ext_coupled_recovery'] = ext_coupled_recovery
    res_df['ext_coupled_no_stages'] = ext_coupled_no_stages
    res_df['ext_coupled_total_area'] = ext_coupled_total_area

    for col, values in production_columns.items():
        res_df[col] = values

    res_df['best_ternary'] = best_ternary
    res_df['best_configuration'] = best_configuration   
    res_df['energy_reduction'] = energy_reduction

    file_path = 'results/'+separation_type+'/'+separation_name+'_'+sol+'_'+mem+'.csv'
    res_df.to_csv(file_path)
    model.energetics.ternary_inf_data_preprocessing(file_path)
    c = (sol,mem)
    model.energetics.ternary_techno_data_processing(c,file_path)