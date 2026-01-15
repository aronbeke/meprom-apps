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


def ternary_separation_set(csv_path, results_path, cratio_0, cratio_target, separation_type, max_reference_concentration = 10):
    input_df = pd.read_csv(csv_path)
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

    records = []

    for idx, row in input_df.iterrows():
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

        record = {
            'solute_smiles_1': solute_smiles_1,
            'solute_smiles_2': solute_smiles_2,
            'solvent': solvent,
            'membrane': membrane,
            'solvent_smiles': solvent_smiles,
            'solvent_viscosity': solvent_viscosity,
            'solvent_density': solvent_density,
            'extractor_solvent': extractor_solvent,
            'extractor_solvent_smiles': extractor_solvent_smiles,
            'permeance': permeance,
            'solute_diffusivity_1': solute_diffusivity_1,
            'solute_diffusivity_2': solute_diffusivity_2,
            'solute_density_1': solute_density_1,
            'solute_density_2': solute_density_2,
            'solute_mw_1': solute_mw_1,
            'solute_mw_2': solute_mw_2,
            'solute_solubility_1': solute_solubility_1,
            'solute_solubility_2': solute_solubility_2,
            'solute_extractor_solubility_1': solute_extractor_solubility_1,
            'solute_extractor_solubility_2': solute_extractor_solubility_2,
            'solute_rejection_1': solute_rejection_1,
            'solute_rejection_2': solute_rejection_2,
            'similarity': similarity,
            'similarity_level': similarity_level,
            'solute_molar_volume_1': solute_molar_volume_1,
            'solute_molar_volume_2': solute_molar_volume_2,
            'solute_permeance_1': solute_permeance_1,
            'solute_permeance_2': solute_permeance_2,
        }

        pm = model.energetics.initiate_separation_parameters_appdata(solvent,permeance,heat_integration_efficiency)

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

        reference_solubility = min(0.25*pm['solubility'][0],0.25*pm['solubility'][1], max_reference_concentration)
            
        if cratio_0 >= 1:
            c0 = reference_solubility
            c1 = c0 / cratio_0
            c0_actual = [c0, c1]
        else:
            c1 = reference_solubility
            c0 = cratio_0 * c1
            c0_actual = [c0, c1]               

        if separation_type == 'solute_separation':
            molar_energies, recoveries, no_of_stages, areas = model.energetics.solute_separation_energy(c0_actual,cratio_target,pm,target_is_max=False)
        elif separation_type == 'impurity_removal':
            molar_energies, recoveries, no_of_stages, areas = model.energetics.impurity_removal_energy(c0_actual,cratio_target,pm,target_is_max=False)

        record['nf_ternary_energy'] = molar_energies['nf_ternary']
        record['nf_nf_energy'] = molar_energies['nf-nf']
        record['nf_nf_ternary_energy'] = molar_energies['nf-nf (ternary)']
        record['nf_evap_energy'] = molar_energies['nf-eva']
        record['nf_coupled_energy'] = molar_energies['nf-cpld']
        record['nf_coupled_ternary_energy'] = molar_energies['nf-cpld (ternary)']
        record['nf_coupled_nf_energy'] = molar_energies['nf-cpld (nf)']
        record['nf_coupled_evap_energy'] = molar_energies['nf-cpld (eva)']

        record['ext_nf_energy'] = molar_energies['ext-nf']
        record['ext_evap_energy'] = molar_energies['ext-eva']
        record['ext_coupled_energy'] = molar_energies['ext-cpld']
        record['ext_coupled_nf_energy'] = molar_energies['ext-cpld (nf)']
        record['ext_coupled_evap_energy'] = molar_energies['ext-cpld (eva)']

        record['nf_nf_recovery'] = recoveries['nf-nf']
        record['nf_nf_no_stages'] = no_of_stages['nf-nf']
        record['nf_nf_total_area'] = areas['nf-nf']
        record['nf_evap_recovery'] = recoveries['nf-eva']
        record['nf_evap_no_stages'] = no_of_stages['nf-eva']
        record['nf_evap_total_area'] = areas['nf-eva']
        record['nf_coupled_recovery'] = recoveries['nf-cpld']
        record['nf_coupled_no_stages'] = no_of_stages['nf-cpld']
        record['nf_coupled_total_area'] = areas['nf-cpld']

        record['ext_nf_recovery'] = recoveries['ext-nf']
        record['ext_nf_no_stages'] = no_of_stages['ext-nf']
        record['ext_nf_total_area'] = areas['ext-nf']
        record['ext_evap_recovery'] = recoveries['ext-eva']
        record['ext_evap_no_stages'] = no_of_stages['ext-eva']
        record['ext_evap_total_area'] = areas['ext-eva']
        record['ext_coupled_recovery'] = recoveries['ext-cpld']
        record['ext_coupled_no_stages'] = no_of_stages['ext-cpld']
        record['ext_coupled_total_area'] = areas['ext-cpld']

        # Determine best configuration
        nf_cpld_energy = molar_energies['nf-cpld']
        ext_cpld_energy = molar_energies['ext-cpld']
        record['lowest_energy'] = nf_cpld_energy  # default, may be overwritten

        if (np.isinf(nf_cpld_energy) and np.isinf(ext_cpld_energy)) or (np.isnan(nf_cpld_energy) and np.isnan(ext_cpld_energy)):
            record['best_ternary'] = 'none'
            record['best_configuration'] = 'none'
        elif nf_cpld_energy < ext_cpld_energy:
            record['best_ternary'] = 'nanofiltration'
            record['lowest_energy'] = nf_cpld_energy
            novel_nf_molar_energy_demand = record['nf_coupled_nf_energy']
            novel_eva_molar_energy_demand = record['nf_coupled_evap_energy']
            novel_recovery = record['nf_coupled_recovery']
            area_mem = record['nf_coupled_total_area']  # m2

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
            area_mem = record['ext_coupled_total_area']  # m2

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

        # Energy reduction
        record['energy_reduction'] = reduction_calculation(molar_energies['ext-eva'], record['lowest_energy'])

        if record['best_configuration'] == 'none':
            for key in electricity_kg_co2_eq.keys():
                record[key + '_gwp_reduction'] = 0.0
            for key in electricity_kg_co2_eq.keys():
                record[key + '_gwp_reduction'] = 0.0
        else:
            # Sustainability in 4 countries
            # Approximative production rate

            prod_rate = c0 * permeance * 3600 * pm['p0'] * pm['A'] * pm['n_elements'] * 0.5 # mol/h

            if prod_rate == 0:
                prod_rate = 1e-6

            membrane_co2eq_per_mol_product = (co2eq_membrane * area_mem) / (membrane_lifetime * prod_rate)
            membrane_cost_per_mol_product = (cost_membrane * area_mem) / (membrane_lifetime * prod_rate)

            for key in electricity_kg_co2_eq.keys():
                reference_co2 = (heat_kg_co2_eq[key] / 3.6e6) * molar_energies['ext-eva']
                novel_co2 = (electricity_kg_co2_eq[key] / 3.6e6) * novel_nf_molar_energy_demand + (heat_kg_co2_eq[key] / 3.6e6) * novel_eva_molar_energy_demand + membrane_co2eq_per_mol_product
                co2eq_reduction = reduction_calculation(reference_co2, novel_co2)

                record[key + '_gwp_reduction'] = co2eq_reduction  # kgCO2eq / mol product

            for key in electricity_usd.keys():
                reference_cost = (heat_usd[key] / 3.6e6) * molar_energies['ext-eva']
                novel_cost = (electricity_usd[key] / 3.6e6) * novel_nf_molar_energy_demand + (electricity_usd[key] / 3.6e6) * novel_eva_molar_energy_demand + membrane_cost_per_mol_product
                cost_reduction = reduction_calculation(reference_cost, novel_cost)

                record[key + '_cost_reduction'] = cost_reduction  # USD / mol product


        records.append(record)
        print('Sample',idx,'rejections:',[round(pm['R'][0],2),round(pm['R'][1],2)],'Reduction (%):',round(100*record['energy_reduction'],1),'with',record['best_configuration'])

    results_df = pd.DataFrame(records)
    results_df.to_csv(results_path)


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
            molar_energies, recoveries, no_of_stages, areas = model.energetics.solute_separation_energy(c0_actual,cratio_target,pm,target_is_max=False)
        elif separation_type == 'impurity_removal':
            molar_energies, recoveries, no_of_stages, areas = model.energetics.impurity_removal_energy(c0_actual,cratio_target,pm,target_is_max=False)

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

    res_df['best_ternary'] = best_ternary
    res_df['best_configuration'] = best_configuration   
    res_df['energy_reduction'] = energy_reduction

    file_path = 'results/'+separation_type+'/'+separation_name+'_'+sol+'_'+mem+'.csv'
    res_df.to_csv(file_path)
    model.energetics.ternary_inf_data_preprocessing(file_path)
    c = (sol,mem)
    model.energetics.ternary_techno_data_processing(c,file_path)