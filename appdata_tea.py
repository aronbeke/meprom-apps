import sys
import model.dataset_calculations
import pandas as pd
import numpy as np

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python appdata_tea.py <dset1> <dset2>")
        sys.exit(1)

    dset1 = sys.argv[1]
    dset2 = sys.argv[2]

    cratio_0 = 10
    cratio_target = 1000
    separation_type = 'impurity_removal'

    solvents = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate', 'Methyl tetrahydrofuran', 'Toluene', 'Water']

    for solvent in solvents:
        input_path = 'data/appdata/tea_samples/'+dset1+'_'+dset2+'_'+solvent+'.csv'
        results_path = 'results_appdata/tea/'+dset1+'_'+dset2+'_'+solvent+'_10_to_1000_results.csv'

        model.dataset_calculations.ternary_separation_set(input_path, results_path, cratio_0, cratio_target, separation_type, max_reference_concentration = 10) # mol /m3

        df = pd.read_csv(results_path)

        ref_col = 'ext_evap_recovery'
        cols = ['nf_nf_recovery', 'nf_evap_recovery', 'nf_coupled_recovery',
                'ext_nf_recovery', 'ext_coupled_recovery']

        all_cols = ['ext_evap_recovery','nf_nf_recovery', 'nf_evap_recovery', 'nf_coupled_recovery',
        'ext_nf_recovery', 'ext_coupled_recovery']

        # get highest novel recovery per row (ignoring NaNs)
        highest_novel_recovery = df[cols].max(axis=1, skipna=True)

        highest_recovery = df[all_cols].max(axis=1, skipna=True)

        # reference recovery
        reference_recovery = df[ref_col]

        # compute recovery increase, ensuring no division by zero
        recovery_increase = highest_novel_recovery - reference_recovery
        recovery_increase = recovery_increase.clip(lower=0)  # max(0, value)

        df['recovery_increase'] = recovery_increase
        df['highest_recovery'] = highest_recovery

        rec_cols_by_best = {
            'nanofiltration': 'nf_coupled_recovery',
            'extraction': 'ext_coupled_recovery',
            'none': 'ext_coupled_recovery'
        }

        cols = df['best_ternary'].map(rec_cols_by_best)      # column names
        df['recovery_for_best'] = df.to_numpy()[np.arange(len(df)), df.columns.get_indexer(cols)]

        # overwrite the file or output somewhere else
        df.to_csv(results_path, index=False)

    
