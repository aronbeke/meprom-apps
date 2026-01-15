import numpy as np
import optimization.opti_multiobjective
import optimization.opti_initialize

################ OPTIMIZATION #################

stages_per_config = 4
no_of_models = 10
stage_type = 'spiral_wound'
transport_model = 'sd' # sd or pf or sdc

# 'retentate_recovery' or 'retentate_concentration' or retentate_molar_power' or 'retentate_separation_factor'
constraint_type = 'retentate_recovery'
objective_type = 'retentate_separation_factor'
# constraint_levels = [0.86,0.88,0.9,0.92,0.94,0.96,0.98]
constraint_levels = [0.40,0.50,0.60,0.70,0.80,0.85,0.90,0.95]
#constraint_levels = [1,2,3,4,5,6,7,8,9,10,11,12]

# opti_name = 'obj_'+objective_type+'_con_'+constraint_type
opti_name = 'conc_constrained_obj_'+objective_type+'_con_'+constraint_type
target_folder = 'results_appdata/optimization/'

#folds = [0,1,2,3,4,'mean']
folds = ['mean']

for fold in folds:
    pm, pm_sim = optimization.opti_initialize.load_problem(fold=fold,
                                                           n_stages=stages_per_config,
                                                           stage_type=stage_type,
                                                           transport_model=transport_model)

    opti_type = opti_name + 'fold' + str(fold) 
    # optimization.opti_multiobjective.multiobjective_optimization_multistart(opti_type,
    #                                                                         target_folder,
    #                                                                         no_of_models,
    #                                                                         pm,
    #                                                                         pm_sim,
    #                                                                         constraint_type,
    #                                                                         objective_type,
    #                                                                         constraint_levels,
    #                                                                         additional_rec_constraint=0)
    
    input_file = target_folder+'opti_'+transport_model+'_'+opti_type

    ### PARETO SELECTION

    #input_file = input_file + '_validation'
    # if objective_type != 'retentate_molar_power' and objective_type == 'retentate_separation_factor':
    #     optimization.opti_multiobjective.pareto_selector(input_file,'RET_REC','RET_SEP_FACTOR',competing='true')
    # elif objective_type != 'retentate_molar_power' and objective_type == 'retentate_concentration':
    #     optimization.opti_multiobjective.pareto_selector(input_file,'RET_REC','RET_FINAL_CONC0',competing='true')
    # elif objective_type == 'retentate_molar_power' and constraint_type == 'retentate_separation_factor':
    #     optimization.opti_multiobjective.pareto_selector(input_file,'RET_SEP_FACTOR','RET_MOL_POWER',competing='2min')
    # elif objective_type == 'retentate_molar_power' and constraint_type == 'retentate_concentration':
    #     optimization.opti_multiobjective.pareto_selector(input_file,'RET_FINAL_CONC0','RET_MOL_POWER',competing='2min')
    # else:
    #     print('Unknown pareto')

    # ### VALIDATION

    input_file = input_file + '_pareto'
    optimization.opti_initialize.sim_validation(input_file, pm_sim)

    ### SUSTAINABILITY CALCULATION

    # input_file = input_file + '_pareto'
    # optimization.opti_multiobjective.energy_and_gwp_calculation(input_file, pm, rho_solvent, M_solvent, dH_solvent)
    