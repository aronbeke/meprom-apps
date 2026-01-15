import pandas as pd
import numpy as np
import optimization.opti_initialize
import optimization.opti_model
from optimization.utils import *

def multiobjective_optimization_multistart(opti_type,
                                           target_folder,
                                           no_of_models,
                                           pm,
                                           pm_sim,
                                           constraint_type,
                                           objective_type,
                                           constraint_levels,
                                           initialization=None,
                                           additional_rec_constraint=0):
    '''
    Multiobjective optimization, multistart.
    Initialization:
    if None: random
    or list of process parameter dictionaries
    '''

    if initialization != None:
        assert len(initialization) == no_of_models, "No. of models should equal no. of initializations."

    prefix = 'opti_'+pm['transport_model']+'_'
    file_name = prefix+opti_type
    
    dp_max = pm['dp_max']

    length = len(constraint_levels)*no_of_models

    SOLVENT_RET_REC = np.zeros(length)
    SOLVENT_PER_REC = np.zeros(length)
    RET_REC = np.zeros(length)
    PER_REC = np.zeros(length)
    RET_SEP_FACTOR = np.zeros(length)
    PER_SEP_FACTOR = np.zeros(length)
    RET_MOL_POWER = np.zeros(length)
    RET_FINAL_CONC0 = np.zeros(length)
    RET_FINAL_CONC1 = np.zeros(length)
    PER_FINAL_CONC0 = np.zeros(length)
    PER_FINAL_CONC1 = np.zeros(length)
    FEED_PRESSURE = np.zeros(length)
    PERMEATE_PRESSURES = []
    LAMBDA = []
    PI = []
    DILUTION_FRACTIONS = []
    FEED_FRACTIONS = []
    LAMBDA_NORM = []
    PI_NORM = []
    OPTIMAL = np.zeros(length)


    i = 0
    for cl in constraint_levels:

        for model_idx in range(no_of_models): 
            print(i)
            if additional_rec_constraint == 0:
                constraints={constraint_type:cl}
            else:
                constraints={constraint_type:cl, 'recovery':additional_rec_constraint}
            objective = objective_type

            # BUILD MODEL

            pyomo_model = optimization.opti_model.NFSystem_model(constraints, objective, pm)

            # INITIALIZE
            if initialization == None:
                init_pm = {
                    'p_feed_min' : dp_max*0.8,
                    'p_feed_max' : dp_max
                }
                pyomo_model, init_parameters = optimization.opti_initialize.random_initialization(pyomo_model,pm_sim,init_pm)
            else:
                pyomo_model, status = optimization.opti_initialize.nf_initialization(pyomo_model, initialization[model_idx], pm_sim)

            # OPTIMIZE AND TRANSFER
            pyomo_model, _, pyomo_optimal = optimization.opti_model.optimize(pyomo_model,solver='ipopt')

            OPTIMAL[i] = pyomo_optimal
            SOLVENT_RET_REC[i] = pyomo_model.retentate_solvent_recovery.value
            SOLVENT_PER_REC[i] = pyomo_model.permeate_solvent_recovery.value
            RET_REC[i] = pyomo_model.retentate_recovery[0].value
            PER_REC[i] = pyomo_model.permeate_recovery[0].value
            RET_SEP_FACTOR[i] = pyomo_model.retentate_separation_factor[0,1].value
            PER_SEP_FACTOR[i] = pyomo_model.permeate_separation_factor[1,0].value
            RET_MOL_POWER[i] = pyomo_model.retentate_molar_power[0].value
            RET_FINAL_CONC0[i] = pyomo_model.retentate_concentration[0].value
            RET_FINAL_CONC1[i] = pyomo_model.retentate_concentration[1].value
            PER_FINAL_CONC0[i] = pyomo_model.permeate_concentration[0].value
            PER_FINAL_CONC1[i] = pyomo_model.permeate_concentration[1].value
            FEED_PRESSURE[i] = pyomo_model.p_feed.value
            PERMEATE_PRESSURES.append(str([pyomo_model.stages[i].pp.value for i in range(pm['nst'])]))
            LAMBDA.append(str(pyomo_to_np_array(pyomo_model.Lambda, sizes=[pm['nst'],pm['nst']], dimesions=2).tolist()))
            PI.append(str(pyomo_to_np_array(pyomo_model.Pi, sizes=[pm['nst'],pm['nst']], dimesions=2).tolist()))
            DILUTION_FRACTIONS.append(str(pyomo_to_np_array(pyomo_model.dNorm, sizes=[pm['nst'],1], dimesions=1).tolist()))
            FEED_FRACTIONS.append(str(pyomo_to_np_array(pyomo_model.fNorm, sizes=[pm['nst'],1], dimesions=1).tolist()))
            LAMBDA_NORM.append(str(pyomo_to_np_array(pyomo_model.LambdaNorm, sizes=[pm['nst'],pm['nst']], dimesions=2).tolist()))
            PI_NORM.append(str(pyomo_to_np_array(pyomo_model.PiNorm, sizes=[pm['nst'],pm['nst']], dimesions=2).tolist()))
        
            i += 1

    # Create a dictionary to hold the results
    res_data_all = {
        'SOLVENT_RET_REC': SOLVENT_RET_REC,
        'SOLVENT_PER_REC': SOLVENT_PER_REC,
        'RET_REC': RET_REC,
        'PER_REC': PER_REC,
        'RET_SEP_FACTOR': RET_SEP_FACTOR,
        'PER_SEP_FACTOR': PER_SEP_FACTOR,
        'RET_MOL_POWER': RET_MOL_POWER,
        'RET_FINAL_CONC0': RET_FINAL_CONC0,
        'RET_FINAL_CONC1': RET_FINAL_CONC1,
        'PER_FINAL_CONC0': PER_FINAL_CONC0,
        'PER_FINAL_CONC1': PER_FINAL_CONC1,
        'FEED_PRESSURE': FEED_PRESSURE,
        'PERMEATE_PRESSURES': PERMEATE_PRESSURES,
        'LAMBDA': LAMBDA,
        'PI': PI,
        'DILUTION_FRACTIONS': DILUTION_FRACTIONS,
        'FEED_FRACTIONS': FEED_FRACTIONS,
        'LAMBDA_NORM': LAMBDA_NORM,
        'PI_NORM': PI_NORM,
        'OPTIMAL': OPTIMAL
    }

    results_all_df = pd.DataFrame(res_data_all)

    results_all_df.to_csv(target_folder+file_name+".csv")


def pareto_selector(file_name_without_csv,objective1,objective2,competing='true'):
    '''
    competing: 
    true -> classical pareto trade-off
    1min -> minimizing objective 1, maximizing objective 2
    2min -> minimizing objective 2, maximizing objective 1
    '''

    # Step 1: Read the CSV file
    input_file_path = file_name_without_csv+'.csv'
    output_file_path = file_name_without_csv+'_pareto.csv'

    df = pd.read_csv(input_file_path)

    # Step 2: Identify Pareto-optimal records based on objectives A and B
    pareto_optimal = []
    pareto_optimal_points = []

    for index, row in df.iterrows():
        current_point = (round(row[objective1],4), round(row[objective2],4))
        is_pareto_optimal = True
        is_feasible = True
        # if np.abs(row['SIM_SEP_FACTOR'] - row['SEP_FACTOR'])/row['SIM_SEP_FACTOR'] > 0.1:
        #     is_feasible = False
        for idx, rw in df.iterrows():
            current_point2 = (round(rw[objective1],4), round(rw[objective2],4))
            if competing == 'true':
                if (current_point2[0] >= current_point[0] and current_point2[1] >= current_point[1] and (current_point2[0] != current_point[0] or current_point2[1] != current_point[1])) or current_point in pareto_optimal_points:
                    is_pareto_optimal = False
                    break
            elif competing == '1min':
                if (current_point2[0] <= current_point[0] and current_point2[1] >= current_point[1] and (current_point2[0] != current_point[0] or current_point2[1] != current_point[1])) or current_point in pareto_optimal_points:
                    is_pareto_optimal = False
                    break
            elif competing == '2min':
                if (current_point2[0] >= current_point[0] and current_point2[1] <= current_point[1] and (current_point2[0] != current_point[0] or current_point2[1] != current_point[1])) or current_point in pareto_optimal_points:
                    is_pareto_optimal = False
                    break
        if is_pareto_optimal and row['OPTIMAL'] == 1 and is_feasible:
            pareto_optimal.append(row)
            pareto_optimal_points.append(current_point)

    pareto_df = pd.DataFrame(pareto_optimal)

    # Step 3: Save the Pareto-optimal records as another CSV file
    pareto_df.to_csv(output_file_path, index=False)
