import numpy as np
import optimization.opti_model as opt
import optimization.opti_initialize as init
import optimization.utils

stages = 3
stage_type = 'spiral_wound'
transport_model = 'sd'

pm, pm_sim = init.load_test_problem(fold = 0,
                               n_stages=stages,
                               stage_type=stage_type,
                               transport_model=transport_model,
                               )


# OPTIMIZATION
constraints={'retentate_recovery':0.90}
objective = 'retentate_separation_factor'

process_parameters = {
    'p_feed': 2e6,
    'pp_list': [0.5e6, 0.5e6, 0.5e6],
    'LambdaNorm_mx': np.array([[0.0, 1.0, 0.0],
                           [0.0, 0.0, 1.0],
                           [0.0, 0.0, 0.0]]),
    'PiNorm_mx': np.array([[0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0]]),
    'dNorm_vector': np.array([0.1, 0.1, 0.1]),
    'fNorm_vector': np.array([1.0, 0.0, 0.0]),
}

model = opt.NFSystem_model(constraints,objective,pm)

model, status = init.nf_initialization(model,process_parameters,pm_sim)

model, solv_results, optimal = opt.optimize(model,solver='ipopt')

print('####################################################################')
print('Optimization results:')
print('Optimal:', optimal)
print('Retentate separation factor:', model.retentate_separation_factor[0,1].value)
print('Retentate recovery:', model.retentate_recovery[0].value)
print('####################################################################')
print('Lambda matrix:')
print(optimization.utils.pyomo_to_np_array(model.Lambda, sizes = [pm['nst'],pm['nst']]))
print('\n')
print('Pi matrix:')
print(optimization.utils.pyomo_to_np_array(model.Pi, sizes = [pm['nst'],pm['nst']]))
print('\n')
print('Dilution vector:')
print(optimization.utils.pyomo_to_np_array(model.d, sizes = [pm['nst']], dimesions=1))
print('\n')
print('Feed splitting:')
print(optimization.utils.pyomo_to_np_array(model.f, sizes = [pm['nst']], dimesions=1))
print('Permeate pressures:')
print([model.stages[i].Fp.value for i in range(pm['nst'])])
print('\n')
print('Final retentate:')
print(model.retentate_flow_rate.value)
print('\n')
print('Final permeate:')
print(model.permeate_flow_rate.value)
print('####################################################################')