import pandas as pd
import numpy as np
from math import floor
import sys

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python appdata_national_mapping.py <suffix>")
        sys.exit(1)

    suffix = sys.argv[1]

    cost_membrane = 500 #USD/m2
    co2eq_membrane = 5.357 # kg co2eq/m2
    membrane_lifetime = 8766 # h
    cratio_0 = 1
    p0 = 3e6
    A = 40
    n_e = 3
    max_reference_concentration = 10

    solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']
    dataset_pairs = [ ('fda', 'genotoxic'), ('fda', 'retro'), ('fda', 'catalyst'), ('fda', 'fda_i'), ('uspto_p','genotoxic'), ('uspto_p','uspto_r'), ('uspto_p','catalyst'),
                    ('uspto_p','uspto_i'), ('coconut','pollutants'), ('coconut','surfs'), ('coconut','ppps'), ('pigs','pollutants'), ('pigs','surfs'), ('pigs','ppps')]

    def ternary_cost_and_co2_calculation(data_df,cost_heat,cost_elec,cost_membrane,co2eq_heat,co2eq_elec,co2eq_membrane,membrane_lifetime):
        '''
        cost has to be in USD/kWh and USD/m2
        co2eq has to be in kg/kWh and kg/m2
        membrane lifetime in h
        production rate in mol/h

        array-compatible
        '''

        e_heat_opt = []
        e_elec_opt = []
        prod_rate_list = []

        # Determine best configuration
        for i in range(len(data_df)):
            nf_cpld_energy = data_df['nf_coupled_energy'].iloc[i]
            ext_cpld_energy = data_df['ext_coupled_energy'].iloc[i]

            if (np.isinf(nf_cpld_energy) and np.isinf(ext_cpld_energy)) or (np.isnan(nf_cpld_energy) and np.isnan(ext_cpld_energy)):
                e_heat_opt.append(float('inf'))
                e_elec_opt.append(float('inf'))
            elif nf_cpld_energy < ext_cpld_energy:
                e_elec_opt.append(data_df['nf_coupled_nf_energy'].iloc[i])
                e_heat_opt.append(data_df['nf_coupled_evap_energy'].iloc[i])
            else:
                e_elec_opt.append(data_df['ext_coupled_nf_energy'].iloc[i])
                e_heat_opt.append(data_df['ext_coupled_evap_energy'].iloc[i])

            reference_solubility = min(0.25*data_df['solute_solubility_1'].iloc[i],0.25*data_df['solute_solubility_2'].iloc[i], max_reference_concentration)
            
            if cratio_0 >= 1:
                c0 = reference_solubility
                c1 = (1/cratio_0) * c0
            else:
                c1 = reference_solubility
                c0 = cratio_0 * c1

            prod_rate = c0 * data_df['permeance'].iloc[i] * 3600 * p0 * A * n_e * 0.5 # mol/h
            if prod_rate == 0:
                prod_rate = 1e-6
            prod_rate_list.append(prod_rate)

        data_df['e_heat_best'] = e_heat_opt
        data_df['e_electricity_best'] = e_elec_opt
        prod_rate = np.array(prod_rate_list)

        best_ternary = data_df['best_ternary']
        nf_area = data_df['nf_coupled_total_area']
        ext_area = data_df['ext_coupled_total_area']
        energy_heat_ref = data_df['ext_evap_energy']
        energy_heat_opt,energy_elec_opt = data_df['e_heat_best'],data_df['e_electricity_best']
        solute_solubility_1, solute_solubility_2, permeance = data_df['solute_solubility_1'], data_df['solute_solubility_2'], data_df['permeance']

        # CONVERTING TO JOULE REFERENCE
        cost_heat = cost_heat / 3600000
        cost_elec = cost_elec / 3600000
        co2eq_heat = co2eq_heat / 3600000
        co2eq_elec = co2eq_elec / 3600000

        # AREAS

        area_opt = np.zeros(len(best_ternary))
        for i in range(len(best_ternary)):
            if str(best_ternary.iloc[i]) == 'nanofiltration':
                area_opt[i] = nf_area.iloc[i]
            else:
                area_opt[i] = ext_area.iloc[i]

        # CALCULATIONS

        membrane_co2eq_per_mol_product = (co2eq_membrane * area_opt) / (membrane_lifetime * prod_rate)
        membrane_cost_per_mol_product = (cost_membrane * area_opt) / (membrane_lifetime * prod_rate)

        reference_co2 = co2eq_heat*energy_heat_ref
        novel_co2 = co2eq_heat*energy_heat_opt + co2eq_elec*energy_elec_opt + membrane_co2eq_per_mol_product
        co2eq_reduction = np.divide((reference_co2-novel_co2),reference_co2)

        reference_cost = cost_heat*energy_heat_ref
        novel_cost = cost_heat*energy_heat_opt + cost_elec*energy_elec_opt + membrane_cost_per_mol_product
        cost_reduction = np.divide((reference_cost-novel_cost),reference_cost)

        co2eq_reduction = np.nan_to_num(co2eq_reduction, nan=0, posinf=0)
        co2eq_reduction[co2eq_reduction < 0] = 0

        cost_reduction = np.nan_to_num(cost_reduction, nan=0, posinf=0)
        cost_reduction[cost_reduction < 0] = 0

        return cost_reduction, co2eq_reduction


    # SOLUTE SEPARATION COMBOS ################################
    countries_df = pd.read_csv("results_appdata/technoeconomic_results_by_country_input.csv")
    countries_length = len(countries_df['country'])

    co2eq_reduction_per_country = np.zeros(countries_length)
    cost_reduction_per_country = np.zeros(countries_length)

    for j in range(countries_length):
        co2eq_red = 0

        combos_len = len(dataset_pairs)
        lengths = np.zeros(combos_len)
        mean_co2s = np.zeros(combos_len)
        mean_costred = np.zeros(combos_len)
        mean_thresholds = np.zeros(combos_len)

        i = 0
        for dset1, dset2 in dataset_pairs:
            data_df = pd.read_csv(f'results_appdata/tea_aggregated/{dset1}_{dset2}{suffix}_results.csv')

            cost_heat = countries_df['s_h_usd_kwh'].iloc[j]
            cost_elec = countries_df['s_e_usd_kwh'].iloc[j]
            co2eq_heat = countries_df['h_kg_co2_eq'].iloc[j]
            co2eq_elec = countries_df['e_kg_co2_eq'].iloc[j]

            cost_red_arr,co2eq_red_arr = ternary_cost_and_co2_calculation(data_df, cost_heat,cost_elec,cost_membrane,co2eq_heat,co2eq_elec,co2eq_membrane,membrane_lifetime)
            
            mean_co2s[i] = co2eq_red_arr.mean()
            if np.isnan(mean_co2s[i]):
                mean_co2s[i] = 0
            mean_costred[i] = cost_red_arr.mean()
            if np.isnan(mean_costred[i]):
                mean_costred[i] = 0
            i += 1

        co2eq_red = mean_co2s.mean()
        cost_red = mean_costred.mean()
        co2eq_reduction_per_country[j] = co2eq_red
        cost_reduction_per_country[j] = cost_red

    countries_df[f'co2_reduction_appdata{suffix}'] = co2eq_reduction_per_country
    countries_df[f'cost_reduction_appdata{suffix}'] = cost_reduction_per_country
    countries_df.to_csv(f"results_appdata/technoeconomic_results_by_country{suffix}.csv")