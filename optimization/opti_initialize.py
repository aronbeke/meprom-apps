import optimization.nf_simulation
import optimization.membrane_transport
import numpy as np
import pandas as pd
import warnings
import ast


def load_problem(fold,
                 n_stages: int = 4,
                 stage_type: str = 'spiral_wound',
                 transport_model: str = 'sd',
                 relax: bool = True, # Problem relaxation. If True -> NLP, if False -> MINLP
                 sd_variant: str = 'simplified', # 'simplified': J = L(Cm-Cp), 'classical': J = L(Cm - Cp exp(-nu dp/RT)) (sd only)
                 ):
    
    # Rej1_ensemble = [0.9292255,	0.9095626,	0.93633246,	0.87419045,	0.89755696] # list of rejections for solute 1
    # Rej2_ensemble = [0.40937886, 0.55548084, 0.41597006,	0.5027128,	0.44125798]

    Rej1_ensemble = [0.9514654,0.9390048,0.96653116,0.9260982,0.9621693] # list of rejections for solute 1
    Rej2_ensemble = [0.44279683,0.3202839,0.46925473,0.4178372,0.48311508]

    if fold == 'mean':
        Rej1 = float(np.mean(Rej1_ensemble))
        Rej2 = float(np.mean(Rej2_ensemble))
    else:
        Rej1 = Rej1_ensemble[fold]
        Rej2 = Rej2_ensemble[fold]

    ### SYSTEM PARAMETERS
    pm = {
        'F_feed': 2.5,  # Volumetric flow rate of the feed stream m3/h
        'F_dil_feed': 10.0,
        'A': 40.0,  # m2
        'l_module': 0.97,  # m
        'eta': 1.26,  # kg/mh (VISCOSITY)
        'l_mesh': 0.00327,  # m
        'df': 0.00033,  # m
        'theta': 1.83259571,  # rad
        'n_env': 28,
        'b_env': 0.85,  # m
        'h': 0.0007,  # m
        'rho': 786,  # kg/m3 (solvent DENSITY)
        'T': 303.0,  # K
        'dp_max': 30.0,  # bar
        'pump_eff': 0.85,  # pump efficiency
        'pex_eff': 0.85,  # pressure exchanger efficiency
        'P0': 0.519e-3,  # m3/m2hbar 
        'P1': 0, # m/hbar2
        'b0': 0.20,  # concentration polarization coeff.
        'pressure_drop': False,  # pressure drop
        'model_x': True, # pressure exchange
        'k_mass_fix': 1e-4 * 3600 #m/h
    }

    pm['relax'] = relax

    pm['rejected_solute_idx'] = 0
    pm['permeating_solute_idx'] = 1
    pm['transport_model'] = transport_model
    if transport_model == 'sf':
        pm['sf'] = True
    else:
        pm['sf'] = False

    pm['F_lim'] = pm['F_feed'] + pm['F_dil_feed']

    pm['Di_list'] = [1.6188639165806023e-09 * 3600, 2.184276387234241e-09 * 3600] #m2/h

    pm['c_feed'] = [2.5,2.5]
    pm['c_feed_dict'] = {}
    
    for i in range(len(pm['c_feed'])):
        pm['c_feed_dict'][i] = pm['c_feed'][i]

    pm['ns'] = len(pm['c_feed']) # no. of solutes
 
    pm['ne'] = 3 # no. of elements per stage
    pm['nst'] = n_stages # no. of stages in configuration
    pm['nk'] = 6 # no. of collocation points

    solute_molar_volumes = [0.000186226,	7.233989600923077e-05]
    p_inference = 3e6
    Li1 = optimization.membrane_transport.solute_permeance_from_rejection(Rej1, solute_molar_volumes[0], pm['P0']/1e5, p_inference)
    Li2 = optimization.membrane_transport.solute_permeance_from_rejection(Rej2, solute_molar_volumes[1], pm['P0']/1e5, p_inference)

    pm['Li_list'] = [Li1, Li2]
    pm['Rej_list'] = [Rej1, Rej2]
    pm['nu_list'] = solute_molar_volumes
    pm['sd_variant'] = sd_variant

    if stage_type == 'spiral_wound':
        pm['nn'] = 10 # no. of nodes per element
        pm['fixed_k_mass'] = False
    elif stage_type == 'flat_sheet':
        pm['nn'] = 1
        pm['fixed_k_mass'] = True
    else:
        raise ValueError('Invalid stage type. Choose either "spiral_wound" or "flat_sheet".')


    pm_sim = pm.copy()
    pm_sim['P0'] = pm_sim['P0'] / 1e5
    pm_sim['P1'] = pm_sim['P1'] / 1e10
    pm_sim['dp_max'] = pm_sim['dp_max'] * 1e5

    return pm, pm_sim

def random_initialization(model,pm_sim,init_pm):
    '''
    Main function to be called. Loops with random process parameters until finds a feasible one.
    '''
    feasible = 0
    warnings.simplefilter('error', RuntimeWarning)

    def random_upper_triangular(n, max_row_sum=0.9, seed=None):
        if seed is not None:
            np.random.seed(seed)
            
        A = np.zeros((n, n))
        
        for i in range(n):
            k = n - 1 - i  # number of possible upper entries in this row
            if k > 0:
                vals = np.random.rand(k)
                row_sum = np.sum(vals)
                
                if row_sum > 0:
                    # scale so that total sum <= max_row_sum
                    scale_factor = (np.random.rand() * max_row_sum) / row_sum
                    vals = vals * scale_factor
                
                A[i, i+1:] = vals  # assign to the upper triangle
        
        return A

    while feasible == 0:
        try:
            p_feed = np.random.uniform(init_pm['p_feed_min'],init_pm['p_feed_max'])*1e5 # Pa
            pp_list = list(np.random.uniform((p_feed/1e5)*0.8, p_feed/1e5,size=(pm_sim['nst']))*1e5) # Pa
            f_vector = np.ones(pm_sim['nst']) * (1/pm_sim['nst'])

            # f_vector = np.zeros(pm_sim['nst'])
            # if pm_sim['nst'] >= 3:
            #     f_vector[0] = np.random.uniform(0.5,1)
            #     f_vector[1] = np.random.uniform(0,1 - f_vector[0])
            #     f_vector[2] = 1 - f_vector[0] - f_vector[1]
            # else:
            #     f_vector[0] = 1

            process_parameters = {
                'p_feed': p_feed,
                'pp_list': pp_list,
                'LambdaNorm_mx': random_upper_triangular(pm_sim['nst']),
                'PiNorm_mx': random_upper_triangular(pm_sim['nst']),
                'dNorm_vector': np.random.uniform(0,0.5*(1/pm_sim['nst']),size=(pm_sim['nst'])),
                'fNorm_vector': f_vector,
            }

            print('Initializing with random parameters')
            model, status = nf_initialization(model, process_parameters, pm_sim)
        except RuntimeWarning:
             status = True
        
        if status:
            feasible = 0
        else:
            feasible = 1
    
    return model, process_parameters


def reject_initialization(desc,sol_dict,n_stages,n_solutes,n_elements):
    '''
    Checks whether simulation based on random process parameters is feasible
    '''
    init_error = False

    for i in range(n_stages):
        if desc['Psi_d'][i] < 0:
            init_error = True
            print('Negative dil power')
            break
        for j in range(n_stages):
            if desc['Psi_Lambda'][i,j] < 0:
                init_error = True
                print('Negative Lambda power')
                break

    for idx, el in enumerate(desc.values()):
        try:
            if el < 0:
                init_error = True
                print('Negative characteristic')
                print(idx, el)
                break
        except (TypeError,ValueError):
            pass
        try:
            if np.any(el<0):
                init_error = True
                print('Negative characteristic')
                print(idx, el)
                break
        except (TypeError,ValueError):
            pass

    for i in range(n_stages):
        for d in ['Fr','Fp','F0','p0','pr','pp']:
            if sol_dict[i].simulation[d] < 0:
                init_error = True
                print('Negative flow or pressure')
                break
        for d in ['c0','cr','cp']:
            for j in range(n_solutes):
                if sol_dict[i].simulation[d][j] < 0:
                    init_error = True
                    print('Negative concentration')
                    break
        
        for el in range(n_elements):
            if sol_dict[i].simulation['elements'][el]['p0'] - sol_dict[i].simulation['elements'][el]['pressure_drop'] - sol_dict[i].simulation['elements'][el]['pp'] < 0:
                init_error = True
                break
            for d in ['Fr','Fp','F0','p0','pr','pp']:
                if sol_dict[i].simulation['elements'][el][d] < 0:
                    # print('Infeasible element: ',el,sol_dict[i]['elements'][el][d])
                    init_error = True
                    print('Negative flow or pressure')
                    break
            for d in ['c0','cr','cp']:
                for j in range(n_solutes):
                    if sol_dict[i].simulation['elements'][el][d][j] < 0:
                        # print('Infeasible element: ',el,sol_dict[i]['elements'][el][d])
                        init_error = True
                        print('Negative concentration')
                        break

    return init_error


def nf_initialization(model, process_parameters, pm_sim):
    '''
    Initializes Pyomo model. Rejects initialization if infeasible.
    Status: False = ok, True = infeasible initialization
    x: pressure exchange
    r: recycle (not considered in initialization)
    d: dilution
    transport_model: 'sdc' or 'sd' or 'pf'
    '''

    status = False
    model_x = pm_sim['model_x']
    transport_model = pm_sim['transport_model']
    n_stages = pm_sim['nst']
    n_solutes = pm_sim['ns']
    n_elements = pm_sim['ne']

    nf_system = optimization.nf_simulation.NFSystem(pm_sim, process_parameters)
    nf_system.simulate()
    desc, sol_dict = nf_system.compute_descriptors()
    print('Simulation done')

    status = reject_initialization(desc,sol_dict,n_stages,n_solutes,n_elements)
    if status:
        return model, status
    print("Feasible model found")

    for i in range(n_solutes):
        model.retentate_recovery[i].value = desc['retentate_recovery'][i]
        model.permeate_recovery[i].value = desc['permeate_recovery'][i]
        for j in range(n_solutes):
            model.retentate_separation_factor[i,j].value = desc['retentate_separation_factor'][i,j]
            model.permeate_separation_factor[i,j].value = desc['permeate_separation_factor'][i,j]

    model.retentate_solvent_recovery.value = desc['retentate_solvent_recovery']
    model.permeate_solvent_recovery.value = desc['permeate_solvent_recovery']

    model.dilution_ratio.value = desc['dilution_ratio']
    model.p_dil_pump.value = desc['p_dil_pump'] /1e5

    if model_x == False:
        model.p_feed = process_parameters['p_feed'] /1e5
    else:
        model.p_pump.value = desc['p_pump'] /1e5
        model.p_feed.value = process_parameters['p_feed'] /1e5

    model.power.value = desc['total_power'] /1e5

    for i in range(n_solutes):
        model.retentate_molar_power[i].value = desc['retentate_molar_power'][i] /1e5
        model.permeate_molar_power[i].value = desc['permeate_molar_power'][i] /1e5

    for i in range(n_stages):
        model.d[i].value = process_parameters['dNorm_vector'][i] * pm_sim['F_dil_feed']
        model.dNorm[i].value = process_parameters['dNorm_vector'][i]
        model.f[i].value = process_parameters['fNorm_vector'][i] * pm_sim['F_feed']
        model.fNorm[i].value = process_parameters['fNorm_vector'][i]
        model.Psi_d[i].value = desc['Psi_d'][i] /1e5

    for i in range(n_stages):
        for j in range(n_stages):
            model.Lambda[i,j].value = desc['Lambda_mx'][i,j]
            model.LambdaNorm[i,j].value = process_parameters['LambdaNorm_mx'][i,j]
            model.Pi[i,j].value = desc['Pi_mx'][i,j]
            model.PiNorm[i,j].value = process_parameters['PiNorm_mx'][i,j]
            model.Psi_Lambda[i,j].value = desc['Psi_Lambda'][i,j]
            model.Psi_Pi[i,j].value = desc['Psi_Pi'][i,j]

    model.retentate_flow_rate.value = desc['retentate_flow_rate']
    model.permeate_flow_rate.value = desc['permeate_flow_rate']

    model.retentate_pressure.value = desc['retentate_pressure'] /1e5

    for i in range(n_solutes):
        model.retentate_concentration[i].value = desc['c_retentate'][i]
        model.permeate_concentration[i].value = desc['c_permeate'][i]

    for st in range(n_stages):
        model.stages[st].p0.value = sol_dict[st].simulation['p0'] /1e5
        model.stages[st].pp.value = sol_dict[st].simulation['pp'] /1e5
        model.stages[st].pr.value = sol_dict[st].simulation['pr'] /1e5
        model.stages[st].F0.value = sol_dict[st].simulation['F0']
        model.stages[st].Fr.value = sol_dict[st].simulation['Fr']
        model.stages[st].Fp.value = sol_dict[st].simulation['Fp']
        for i in range(n_solutes):
            model.stages[st].C0[i].value = sol_dict[st].simulation['c0'][i]
            model.stages[st].Cr[i].value = sol_dict[st].simulation['cr'][i]
            model.stages[st].Cp[i].value = sol_dict[st].simulation['cp'][i]

        for el in range(pm_sim['ne']):
            model.stages[st].elems[el].p0.value = sol_dict[st].simulation['elements'][el]['p0'] /1e5
            model.stages[st].elems[el].pp.value = sol_dict[st].simulation['elements'][el]['pp'] /1e5
            model.stages[st].elems[el].pdrop.value = (sol_dict[st].simulation['elements'][el]['p0'] - sol_dict[st].simulation['elements'][el]['pr']) /1e5
            if transport_model == 'sdc':
                model.stages[st].elems[el].beta.value = sol_dict[st].simulation['elements'][el]['beta']
            elif transport_model == 'sd' or transport_model == 'pf':
                for sol in range(pm_sim['ns']):
                    model.stages[st].elems[el].k_mass[sol].value = sol_dict[st].simulation['elements'][el]['k_mass'][sol]
            model.stages[st].elems[el].F0.value = sol_dict[st].simulation['elements'][el]['F0']
            model.stages[st].elems[el].Fr.value = sol_dict[st].simulation['elements'][el]['Fr']
            model.stages[st].elems[el].Fp.value = sol_dict[st].simulation['elements'][el]['Fp']
            dp = (sol_dict[st].simulation['elements'][el]['pr'] - sol_dict[st].simulation['elements'][el]['pp']) /1e5
            for i in range(n_solutes):
                model.stages[st].elems[el].C0[i].value = sol_dict[st].simulation['elements'][el]['c0'][i]
                model.stages[st].elems[el].Cr[i].value = sol_dict[st].simulation['elements'][el]['cr'][i]
                model.stages[st].elems[el].Cp[i].value = sol_dict[st].simulation['elements'][el]['cp'][i]

            for no in range(pm_sim['nn']):
                if transport_model == 'sdc':
                    j_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][3:(3+n_solutes)]
                    cr_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+n_solutes):(3+2*n_solutes)]
                    cm_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+2*n_solutes):(3+3*n_solutes)]
                    c_reduced_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+3*n_solutes+(pm_sim['nk']-1)):(3+3*n_solutes+(pm_sim['nk']-1)+(pm_sim['nk']-1)*n_solutes)]

                    j, cr, cm = np.array([j_list]), np.transpose(np.array([cr_list])), np.transpose(np.array([cm_list]))
                    c_reduced_vector = np.array([c_reduced_list])

                    C_reduced_shape = (pm_sim['nk']-1,n_solutes)

                    J = np.tile(j,(pm_sim['nk']-1,1))
                    V = np.vander(np.linspace(0,1,pm_sim['nk']), pm_sim['nk'], increasing=True)
                    V_inv = np.linalg.inv(V)
                    D_coeff = np.tile(np.array([range(pm_sim['nk'])]),(pm_sim['nk']-1,1))
                    D_vander = np.hstack((np.zeros((pm_sim['nk']-1,1)),np.vander(np.linspace(0,1,pm_sim['nk']-1), pm_sim['nk']-1, increasing=True)))
                    D = np.multiply(D_coeff,D_vander)
                    C_reduced = c_reduced_vector.reshape(C_reduced_shape)
                    C = np.vstack((np.transpose(cm),C_reduced))

                    DCDx = D @ (V_inv @ C)

                    Fr_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][1]
                    Fp_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][2]
                    F0_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['F0']
                    model.stages[st].elems[el].nodes[no].beta.value = np.exp(pm_sim['b0']*(Fp_node/F0_node))
                    model.stages[st].elems[el].nodes[no].dp.value = dp
                    model.stages[st].elems[el].nodes[no].Fr.value = Fr_node
                    model.stages[st].elems[el].nodes[no].Fp.value = Fp_node
                    model.stages[st].elems[el].nodes[no].F0.value = F0_node
                    model.stages[st].elems[el].nodes[no].Jv.value = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][0]
                    for i in range(n_solutes):
                        model.stages[st].elems[el].nodes[no].J[i].value = j_list[i]
                        model.stages[st].elems[el].nodes[no].C0[i].value = sol_dict[st].simulation['elements'][el]['nodes'][no]['c0'][i]
                        model.stages[st].elems[el].nodes[no].Cr[i].value = cr_list[i]
                        for j in range(pm_sim['nk']):
                            model.stages[st].elems[el].nodes[no].C[j,i].value = C[j,i]
                        for j in range(1,pm_sim['nk']):
                            model.stages[st].elems[el].nodes[no].dCdx[j,i].value = DCDx[j-1,i]

                elif transport_model == 'sd' or transport_model == 'pf':
                    j_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][3:(3+n_solutes)]
                    cr_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+n_solutes):(3+2*n_solutes)]
                    cm_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+2*n_solutes):(3+3*n_solutes)]
                    cp_list = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][(3+3*n_solutes):(3+4*n_solutes)]

                    Fr_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][1]
                    Fp_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][2]
                    F0_node = sol_dict[st].simulation['elements'][el]['nodes'][no]['F0']
                    model.stages[st].elems[el].nodes[no].dp.value = dp
                    model.stages[st].elems[el].nodes[no].Fr.value = Fr_node
                    model.stages[st].elems[el].nodes[no].Fp.value = Fp_node
                    model.stages[st].elems[el].nodes[no].F0.value = F0_node
                    model.stages[st].elems[el].nodes[no].Jv.value = sol_dict[st].simulation['elements'][el]['nodes'][no]['sim'][0]
                    for i in range(n_solutes):
                        model.stages[st].elems[el].nodes[no].k_mass[i].value = sol_dict[st].simulation['elements'][el]['k_mass'][i]
                        model.stages[st].elems[el].nodes[no].J[i].value = j_list[i]
                        model.stages[st].elems[el].nodes[no].C0[i].value = sol_dict[st].simulation['elements'][el]['nodes'][no]['c0'][i]
                        model.stages[st].elems[el].nodes[no].Cr[i].value = cr_list[i]
                        model.stages[st].elems[el].nodes[no].Cp[i].value = cp_list[i]
                        model.stages[st].elems[el].nodes[no].Cm[i].value = cm_list[i]

    return model, status


def sim_validation(input_file,pm_sim):
    '''
    pm_sim: simulation parameters dictionary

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
        'DILUTIONS': DILUTIONS,
        'FEED_FRACTIONS': FEED_FRACTIONS,
        'OPTIMAL': OPTIMAL
    }

    '''
    
    df = pd.read_csv(input_file+'.csv')

    length = len(df.index)
    SIM_SOLVENT_RET_REC = np.zeros(length)
    SIM_SOLVENT_PER_REC = np.zeros(length)
    SIM_RET_REC = np.zeros(length)
    SIM_PER_REC = np.zeros(length)
    SIM_RET_SEP_FACTOR = np.zeros(length)
    SIM_PER_SEP_FACTOR = np.zeros(length)
    SIM_RET_MOL_POWER = np.zeros(length)
    SIM_RET_FINAL_CONC0 = np.zeros(length)
    SIM_RET_FINAL_CONC1 = np.zeros(length) 
    SIM_PER_FINAL_CONC0 = np.zeros(length)
    SIM_PER_FINAL_CONC1 = np.zeros(length)
    VAL = []

    for i in range(length):
        process_parameters = {}
        pp_arr = np.array(ast.literal_eval(df['PERMEATE_PRESSURES'].iloc[i]))
        dn_arr = np.array(ast.literal_eval(df['DILUTION_FRACTIONS'].iloc[i]))
        f_arr = np.array(ast.literal_eval(df['FEED_FRACTIONS'].iloc[i]))
        ln_arr =  np.array(ast.literal_eval(df['LAMBDA_NORM'].iloc[i]))
        pn_arr = np.array(ast.literal_eval(df['PI_NORM'].iloc[i]))

        process_parameters['p_feed'] = df['FEED_PRESSURE'].iloc[i]*1e5
        process_parameters['pp_list'] = np.where(pp_arr == 0, 0.0, pp_arr)*1e5
        process_parameters['dNorm_vector'] = np.where(dn_arr == 0, 0.0, dn_arr)
        process_parameters['fNorm_vector'] = np.where(f_arr == 0, 0.0, f_arr)
        process_parameters['LambdaNorm_mx'] = np.where(ln_arr == 0, 0.0, ln_arr)
        process_parameters['PiNorm_mx'] = np.where(pn_arr == 0, 0.0, pn_arr)

        nf_system = optimization.nf_simulation.NFSystem(pm_sim, process_parameters)
        try:
            nf_system.simulate(epsilon=1.0)
            desc, sol_dict = nf_system.compute_descriptors()

            SIM_SOLVENT_RET_REC[i] = desc['retentate_solvent_recovery']
            SIM_SOLVENT_PER_REC[i] = desc['permeate_solvent_recovery']
            SIM_RET_REC[i] = desc['retentate_recovery'][0]
            SIM_PER_REC[i] = desc['permeate_recovery'][0]
            SIM_RET_SEP_FACTOR[i] = desc['retentate_separation_factor'][0,1]
            SIM_PER_SEP_FACTOR[i] = desc['permeate_separation_factor'][1,0]
            SIM_RET_MOL_POWER[i] = desc['retentate_molar_power'][0]
            SIM_RET_FINAL_CONC0[i] = desc['c_retentate'][0]
            SIM_RET_FINAL_CONC1[i] = desc['c_retentate'][1]
            SIM_PER_FINAL_CONC0[i] = desc['c_permeate'][0]
            SIM_PER_FINAL_CONC1[i] = desc['c_permeate'][1]
            VAL.append(1.0)
        except ValueError:
            VAL.append(0.0)

    df['SIM_SOLVENT_RET_REC'] = SIM_SOLVENT_RET_REC
    df['SIM_SOLVENT_PER_REC'] = SIM_SOLVENT_PER_REC
    df['SIM_RET_REC'] = SIM_RET_REC
    df['SIM_PER_REC'] = SIM_PER_REC
    df['SIM_RET_SEP_FACTOR'] = SIM_RET_SEP_FACTOR
    df['SIM_PER_SEP_FACTOR'] = SIM_PER_SEP_FACTOR
    df['SIM_RET_MOL_POWER'] = SIM_RET_MOL_POWER
    df['SIM_RET_FINAL_CONC0'] = SIM_RET_FINAL_CONC0
    df['SIM_RET_FINAL_CONC1'] = SIM_RET_FINAL_CONC1
    df['SIM_PER_FINAL_CONC0'] = SIM_PER_FINAL_CONC0
    df['SIM_PER_FINAL_CONC1'] = SIM_PER_FINAL_CONC1
    df['VALID'] = VAL

    df.to_csv(input_file+'_validation.csv')


    # # SEPARATION FACTOR CONSTRAINED CONCENTRATION
    # process_parameters = {
    #     'p_feed': 30e5,
    #     'pp_list': [4.41e5, 17.6e5, 13.4e5, 0.0e5],
    #     'LambdaNorm_mx': np.array([[0.0, 0.0, 0.35, 0.65], [0.0, 0.0, 0.61, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    #     'PiNorm_mx': np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
    #     'dNorm_vector': np.array([0.0, 0.07, 0.03, 0.0]),
    #     'fNorm_vector': np.array([0.1, 0.0, 0.0, 0.9]),
    # }
