import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
import math
import model.energetics
from model.feasibility import feasibility_class


def class_for_energy(x1,x2,y,length,C=1.0):
    DECISION = np.zeros(length)
    for i in range(length):
        if y[i] < 0.9:
            DECISION[i] = 0
        else:
            DECISION[i] = 1

    # print(DECISION)
    SVM_X = np.transpose(np.concatenate(([x1],[x2])))
    X_train, X_test, y_train, y_test = train_test_split(SVM_X, DECISION, test_size=0.1, random_state=0)
    # DECISION BOUNDARY
    #clf = svm.SVC(kernel='linear',C=C)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C,class_weight='balanced'))
    clf.fit(X_train, y_train)
    scores = cross_val_score(clf, X_train, y_train, cv=5)

    cv_score = scores.mean()
    test_score = clf.score(X_test,y_test)
    w = clf[1].coef_[0]           # w consists of 2 elements
    b = clf[1].intercept_[0]      # b consists of 1 element
    # if std:
    #     x_points = np.linspace(-3, 3)    # generating x-points from -1 to 1
    # else:
    #     x_points = np.linspace(1,200)
    #y_points = -(w[0] / w[1]) * x_points - b / w[1]  # getting
    wei = -(w[0] / w[1])
    bia = - b / w[1] 

    x1m = x1.mean()
    x1s = x1.std()
    x2m = x2.mean()
    x2s = x2.std()
    # y_points = -(w[0] / w[1]) * ys * (x_points-xm)/xs - ys* b / w[1] + ym
    # x_points = x_points*xs + xm
    wei = -((w[0] / w[1]) * x2s) / x1s
    bia = -(-(w[0] / w[1])*x2s*x1m/x1s) - (b * x2s / w[1]) + x2m

    return wei, bia, cv_score, test_score

##################


def _read_tea_records(source):
    '''
    TEA results of one statistics entry: a csv path, a list of csv paths (concatenated, e.g. all solvents of a
    pair) or a DataFrame. Records with invalid inputs (tea_status != 'ok') are left out.
    '''
    if isinstance(source, pd.DataFrame):
        df = source
    elif isinstance(source, (list, tuple)):
        df = pd.concat([pd.read_csv(p, low_memory=False) for p in source], ignore_index=True)
    else:
        df = pd.read_csv(source, low_memory=False)
    if 'tea_status' in df:
        df = df[df['tea_status'] == 'ok'].reset_index(drop=True)
    return df


_CONFIGURATIONS = {'cnf_cnf': ('nanofiltration-nanofiltration', 'nanofiltration'),
                   'cnf_eva': ('nanofiltration-evaporation', 'nanofiltration'),
                   'cnf_coupled': ('nanofiltration-coupled', 'nanofiltration'),
                   'cnf_non': ('nanofiltration-none', 'nanofiltration'),
                   'ext_cnf': ('extraction-nanofiltration', 'extraction'),
                   'ext_eva': ('extraction-evaporation', 'extraction'),
                   'ext_coupled': ('extraction-coupled', 'extraction'),
                   'ext_non': ('extraction-none', 'extraction')}


def _all_record_statistics(df):
    '''
    Statistics of ALL valid records with the previous convention (energy reduction: infeasible extraction with a
    feasible route = 100 %, no feasible route = 0 %; counts of every technology category incl. inseparable).
    '''
    e = df['energy_reduction'].astype(float).clip(lower=0)
    e = e.where(~(e.isna() & np.isposinf(df['ext_evap_energy'].astype(float))), 1.0)
    out = {'avg_e_win': e.mean()}
    for key, (config, ternary) in _CONFIGURATIONS.items():
        out[key] = int(((df['best_configuration'] == config) & (df['best_ternary'] == ternary)).sum())
    out['inseparable'] = int((df['best_ternary'] == 'none').sum())
    for col, key in [('recovery_increase', 'avg_recovery_increase'), ('highest_recovery', 'avg_highest_recovery'),
                     ('recovery_for_best', 'avg_recovery_for_best')]:
        if col in df:
            out[key] = df[col].mean()
    for c in ('EUR', 'USA', 'IND', 'CHN'):
        for k in ('gwp', 'cost'):
            if f'{c}_{k}_reduction' in df:
                out[f'mean_{c}_{k}_reduction'] = df[f'{c}_{k}_reduction'].mean()
    return out


def ternary_statistics(csv_list, id_list, output_path):
    '''
    Statistics per entry of csv_list (a csv path, a list of csv paths or a DataFrame, see _read_tea_records;
    valid records only), labelled by id_list, written to output_path.
    '''
    no_combos = len(csv_list)

    E_WINS = np.zeros(no_combos)
    REC_INC = np.zeros(no_combos)
    REC_MAX = np.zeros(no_combos)
    REC_BEST = np.zeros(no_combos)
    NO_DATAPOINTS = np.zeros(no_combos)
    CNF_CNF = np.zeros(no_combos)
    CNF_EVA = np.zeros(no_combos)
    CNF_OPT = np.zeros(no_combos)
    CNF_NON = np.zeros(no_combos)
    EXT_CNF = np.zeros(no_combos)
    EXT_EVA = np.zeros(no_combos)
    EXT_OPT = np.zeros(no_combos)
    EXT_NON = np.zeros(no_combos)
    IMP = np.zeros(no_combos)   # infeasible (neither NF nor extraction)
    N_BOTH = np.zeros(no_combos)
    N_ONLY_NF = np.zeros(no_combos)
    N_ONLY_EXT = np.zeros(no_combos)
    ALL = {}   # previous convention (all valid records), kept as '<column>_all' (not plotted)
    WEIGHT = np.zeros(no_combos)
    BIAS = np.zeros(no_combos)
    AVG_REC_CNF_OPT = np.zeros(no_combos)
    AVG_REC_EXT_OPT = np.zeros(no_combos)
    AVG_AREA_CNF_OPT = np.zeros(no_combos)
    AVG_AREA_EXT_OPT = np.zeros(no_combos)
    AVG_N_CNF_OPT_TERNARY = np.zeros(no_combos)

    NO_PRA_DATAPOINTS = np.zeros(no_combos)
    AVG_PRA_REF_E_HEAT = np.zeros(no_combos)
    AVG_PRA_OPT_E_HEAT = np.zeros(no_combos)
    AVG_PRA_OPT_E_ELEC = np.zeros(no_combos)
    AVG_PRA_REF_REC = np.zeros(no_combos)
    AVG_PRA_OPT_REC = np.zeros(no_combos)

    GMTONF2 = np.zeros(no_combos)
    DM150 = np.zeros(no_combos)
    DM300 = np.zeros(no_combos)
    SS336 = np.zeros(no_combos)
    PMS600 = np.zeros(no_combos)
    NF270 = np.zeros(no_combos)
    NF90 = np.zeros(no_combos)
    DM500 = np.zeros(no_combos)
    PBI = np.zeros(no_combos)

    EUR_GWP_RED = np.zeros(no_combos)
    USA_GWP_RED = np.zeros(no_combos)
    IND_GWP_RED = np.zeros(no_combos)
    CHN_GWP_RED = np.zeros(no_combos)
    EUR_COST_RED = np.zeros(no_combos)
    USA_COST_RED = np.zeros(no_combos)
    IND_COST_RED = np.zeros(no_combos)
    CHN_COST_RED = np.zeros(no_combos)

    CV_SCORES = np.zeros(no_combos)
    TEST_SCORES = np.zeros(no_combos)

    # E2_rows = []
    # x_rows = []
    # y_rows = []

    for idx in range(no_combos):
        file_df = _read_tea_records(csv_list[idx])

        # Feasibility classes over all valid records; everything below (technology counts, reductions,
        # recoveries, decision boundary) only over the records where NF and extraction are both feasible
        feas = feasibility_class(file_df)
        N_BOTH[idx], N_ONLY_NF[idx] = (feas == 'both').sum(), (feas == 'only_nf').sum()
        N_ONLY_EXT[idx], n_infeasible = (feas == 'only_ext').sum(), (feas == 'infeasible').sum()
        for key, value in _all_record_statistics(file_df).items():
            ALL.setdefault(key, np.full(no_combos, np.nan))[idx] = value
        file_df = file_df[(feas == 'both').to_numpy()].reset_index(drop=True)

        # Determine extractor
        file_df['logPhi1'] = np.log10(file_df['solute_extractor_solubility_1']/file_df['solute_solubility_1'])
        file_df['logPhi2'] = np.log10(file_df['solute_extractor_solubility_2']/file_df['solute_solubility_2'])

        cnf_cnf = len(file_df[(file_df['best_configuration']=='nanofiltration-nanofiltration') & (file_df['best_ternary']=='nanofiltration')])
        cnf_eva = len(file_df[(file_df['best_configuration']=='nanofiltration-evaporation') & (file_df['best_ternary']=='nanofiltration')])
        cnf_mix = len(file_df[(file_df['best_configuration']=='nanofiltration-coupled') & (file_df['best_ternary']=='nanofiltration')])
        cnf_non = len(file_df[(file_df['best_configuration']=='nanofiltration-none') & (file_df['best_ternary']=='nanofiltration')])
        ext_cnf = len(file_df[(file_df['best_configuration']=='extraction-nanofiltration') & (file_df['best_ternary']=='extraction')])
        ext_eva = len(file_df[(file_df['best_configuration']=='extraction-evaporation') & (file_df['best_ternary']=='extraction')])
        ext_mix = len(file_df[(file_df['best_configuration']=='extraction-coupled') & (file_df['best_ternary']=='extraction')])
        ext_non = len(file_df[(file_df['best_configuration']=='extraction-none') & (file_df['best_ternary']=='extraction')])
        infeasible = n_infeasible

        result_tuple = (cnf_cnf,cnf_eva,cnf_mix,cnf_non,ext_cnf,ext_eva,ext_mix,ext_non,infeasible)

        # Set filtered dataframe, calculate delta logPhi and log rej.sel.
        filtered_df = file_df[(file_df['solute_rejection_1']<1) & (file_df['solute_rejection_2']<1)]
        filtered_df.reset_index()
        length = len(filtered_df)

        DLOGP = abs(np.array(filtered_df['logPhi1']) - np.array(filtered_df['logPhi2']))
        REJSEL1 = np.array([np.divide((1 - np.array(filtered_df['solute_rejection_1'])),(1 - np.array(filtered_df['solute_rejection_2'])))])
        REJSEL2 = np.array([np.divide((1 - np.array(filtered_df['solute_rejection_2'])),(1 - np.array(filtered_df['solute_rejection_1'])))])
        REJSELS = np.transpose(np.concatenate((REJSEL1,REJSEL2),axis=0))
        REJSEL = np.log10(np.max(REJSELS,axis=1))

        filtered = {
            'dlogphi' : DLOGP,
            'rejsel' : REJSEL,
            'length' : length
        }

        ### STATISTICS #############

        E_WIN = np.array(file_df['energy_reduction'])
        for i in range(length):
            if E_WIN[i] < 0:
                E_WIN[i] = 0
            if math.isnan(E_WIN[i]) and file_df['ext_evap_energy'].iloc[i] == float('inf'):
                E_WIN[i] = 1

        count = 0
        sum = 0
        for i in E_WIN:
            if np.isnan(i) == False:
                sum += i
                count += 1
        mean_energy = sum/count

        cnf_win_len = len(file_df[(file_df['best_ternary']=='nanofiltration')])
        ext_win_len = len(file_df[(file_df['best_ternary']=='extraction')])
        rec_cnf_opt = np.zeros(cnf_win_len)
        rec_ext_opt = np.zeros(ext_win_len)
        area_cnf_opt = np.zeros(cnf_win_len)
        area_ext_opt = np.zeros(ext_win_len)
        n_cnf_sep = np.zeros(cnf_win_len)
        n_cnf_opt_con = np.zeros(cnf_win_len)
        n_ext_opt_con = np.zeros(ext_win_len)

        i = 0
        j = 0
        k = 0
        for _ in range(len(file_df)):
            if file_df['best_ternary'].iloc[i] == 'nanofiltration':
                rec_cnf_opt[j] = file_df['nf_coupled_recovery'].iloc[i]
                area_cnf_opt[j] = file_df['nf_coupled_total_area'].iloc[i]
                n_cnf_sep[j] = file_df['nf_evap_no_stages'].iloc[i]
                n_cnf_opt_con[j] = file_df['nf_coupled_no_stages'].iloc[i] - file_df['nf_evap_no_stages'].iloc[i]
                j += 1
            elif file_df['best_ternary'].iloc[i] == 'extraction':
                rec_ext_opt[k] = file_df['ext_coupled_recovery'].iloc[i]
                area_ext_opt[k] = file_df['ext_coupled_total_area'].iloc[i]
                if rec_ext_opt[k] == float('inf'):
                    rec_ext_opt[k] = 0
                n_ext_opt_con[k] = file_df['ext_coupled_no_stages'].iloc[i]
                k += 1
            i += 1

        ### CLASSIFICATION ##################

        win2 = np.zeros(length)
        for i in range(length):
            if filtered_df['best_ternary'].iloc[i] == 'nanofiltration':
                win2[i] = 1.0

        x_limit = 2
        y_limit = 10

        x = np.transpose(np.array([REJSEL]))
        y = np.transpose(np.array([DLOGP]))
        e2 = np.transpose(np.array([win2]))

        CLASS_ARRAY = np.concatenate((x,y,e2),axis=1)

        class_df = pd.DataFrame(CLASS_ARRAY,columns=['X','Y','E2'])
        sampled_df = class_df[(class_df['X'] <= x_limit) & (class_df['Y'] <= y_limit)]
        sampled_length = len(sampled_df['X'])
        try:
            wei0, bia0, cv_score0, test_score0 = class_for_energy(sampled_df['X'].to_numpy(),sampled_df['Y'].to_numpy(),sampled_df['E2'].to_numpy(),sampled_length)
        except:
            wei0 = 0
            bia0 = 0
            cv_score0 = 0
            test_score0 = 0

        scores_return = [cv_score0, test_score0]

        ### PRACTICAL STATISTICS ################

        practical_df = file_df[file_df['ext_evap_energy']!=float('inf')]
        practical_length = len(practical_df['solute_rejection_1'])

        avg_e_heat_ref_practical = practical_df['ext_evap_energy'].mean()
        avg_rec_ref_practical = practical_df['ext_evap_recovery'].mean()
        e_heat_opt_practical = np.zeros(practical_length)
        e_elec_opt_practical = np.zeros(practical_length)
        rec_opt_practical = np.zeros(practical_length)
        for i in range(practical_length):
            if practical_df['best_ternary'].iloc[i] == "nanofiltration":
                e_heat_opt_practical[i] = practical_df['nf_coupled_evap_energy'].iloc[i]
                e_elec_opt_practical[i] = practical_df['nf_coupled_nf_energy'].iloc[i]
                rec_opt_practical[i] = practical_df['nf_coupled_recovery'].iloc[i]
            elif practical_df['best_ternary'].iloc[i] == "extraction":
                e_heat_opt_practical[i] = practical_df['ext_coupled_evap_energy'].iloc[i]
                e_elec_opt_practical[i] = practical_df['ext_coupled_nf_energy'].iloc[i]
                rec_opt_practical[i] = practical_df['ext_coupled_recovery'].iloc[i]
        
        avg_e_heat_opt_practical = e_heat_opt_practical.mean()
        avg_e_elec_opt_practical = e_elec_opt_practical.mean()
        avg_rec_opt_practical = rec_opt_practical.mean()

        practicals = {
            'length' : practical_length,
            'avg_e_heat_ref' : avg_e_heat_ref_practical,
            'avg_rec_ref' : avg_rec_ref_practical,
            'avg_e_heat_opt' : avg_e_heat_opt_practical,
            'avg_e_elec_opt' : avg_e_elec_opt_practical,
            'avg_rec_opt' : avg_rec_opt_practical
        }

        ### ASSIGNMENT ##########
        
        mean_recoveries = {}
        mean_areas = {}
        mean_no_stages = {}
        recoveries = {}
        areas = {}
        no_stages = {}

        mean_recoveries['nf_coupled'] = rec_cnf_opt.mean()
        mean_recoveries['ext_coupled'] = rec_ext_opt.mean()
        mean_areas['nf_coupled'] =  area_cnf_opt.mean()
        mean_areas['ext_coupled'] = area_ext_opt.mean()
        mean_no_stages['nf_coupled (ternary)'] = n_cnf_sep.mean()
        mean_no_stages['nf_coupled (binary)'] =  n_cnf_opt_con.mean()
        mean_no_stages['ext_coupled (binary)'] = n_ext_opt_con.mean()

        recoveries['nf_coupled'] = rec_cnf_opt
        recoveries['ext_coupled'] = rec_ext_opt
        areas['nf_coupled'] =  area_cnf_opt
        areas['ext_coupled'] = area_ext_opt
        no_stages['nf_coupled (ternary)'] = n_cnf_sep
        no_stages['nf_coupled (binary)'] =  n_cnf_opt_con
        no_stages['ext_coupled (binary)'] = n_ext_opt_con

        E2_array, X_array, Y_array = sampled_df['E2'].to_numpy(), sampled_df['X'].to_numpy(), sampled_df['Y'].to_numpy()

        classification = {
            'weight0' : wei0,
            'bias0' : bia0,
            'e_array2' : E2_array,
            'x_array' : X_array,
            'y_array' : Y_array,
            'scores' : scores_return,
            'x_limit' : x_limit,
            'y_limit' : y_limit
        }

        NO_DATAPOINTS[idx] = filtered['length']
        WEIGHT[idx], BIAS[idx] = classification['weight0'], classification['bias0'] 
        # E2_row, x, y = classification['e_array2'], classification['x_array'], classification['y_array']
        CNF_CNF[idx] = result_tuple[0]
        CNF_EVA[idx] = result_tuple[1]
        CNF_OPT[idx] = result_tuple[2]
        CNF_NON[idx] = result_tuple[3]
        EXT_CNF[idx] = result_tuple[4]
        EXT_EVA[idx] = result_tuple[5]
        EXT_OPT[idx] = result_tuple[6]
        EXT_NON[idx] = result_tuple[7]
        IMP[idx] = result_tuple[8]
        E_WINS[idx] = mean_energy
        AVG_REC_CNF_OPT[idx] = mean_recoveries['nf_coupled']
        AVG_REC_EXT_OPT[idx] = mean_recoveries['ext_coupled']
        AVG_AREA_CNF_OPT[idx] = mean_areas['nf_coupled']
        AVG_AREA_EXT_OPT[idx] = mean_areas['ext_coupled']
        AVG_N_CNF_OPT_TERNARY[idx] = mean_no_stages['nf_coupled (ternary)']
        CV_SCORES[idx], TEST_SCORES[idx] = classification['scores']
        # E2_rows.append(E2_row)
        # x_rows.append(x)
        # y_rows.append(y)
        NO_PRA_DATAPOINTS[idx] = practicals['length']
        AVG_PRA_REF_E_HEAT[idx] = practicals['avg_e_heat_ref']
        AVG_PRA_REF_REC[idx] = practicals['avg_rec_ref']
        AVG_PRA_OPT_E_HEAT[idx] =  practicals['avg_e_heat_opt']
        AVG_PRA_OPT_E_ELEC[idx] = practicals['avg_e_elec_opt']
        AVG_PRA_OPT_REC[idx] =  practicals['avg_rec_opt']

        REC_INC[idx] = file_df['recovery_increase'].mean()
        REC_MAX[idx] = file_df['highest_recovery'].mean()
        REC_BEST[idx] = file_df['recovery_for_best'].mean()
        EUR_GWP_RED[idx] = file_df['EUR_gwp_reduction'].mean()
        USA_GWP_RED[idx] = file_df['USA_gwp_reduction'].mean()
        IND_GWP_RED[idx] = file_df['IND_gwp_reduction'].mean()
        CHN_GWP_RED[idx] = file_df['CHN_gwp_reduction'].mean()
        EUR_COST_RED[idx] = file_df['EUR_cost_reduction'].mean()
        USA_COST_RED[idx] = file_df['USA_cost_reduction'].mean()
        IND_COST_RED[idx] = file_df['IND_cost_reduction'].mean()
        CHN_COST_RED[idx] = file_df['CHN_cost_reduction'].mean()

        GMTONF2[idx] = len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'GMT-oNF-2')])
        DM150[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'DM150')])
        DM300[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'DM300')])
        SS336[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'SS336')])
        PMS600[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'PMS600')])
        NF270[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'NF270')])
        NF90[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'NF90')])
        DM500[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'DM500')])
        PBI[idx] =  len(file_df[(file_df['best_ternary'] == 'nanofiltration') & (file_df['membrane'] == 'PBI')])

    stat_df = pd.DataFrame({"avg_e_win": E_WINS})
    stat_df['id'] = id_list
    stat_df['datapoints'] = NO_DATAPOINTS
    stat_df['practical_datapoints'] = NO_PRA_DATAPOINTS
    stat_df['cnf_cnf'] = CNF_CNF
    stat_df['cnf_eva'] = CNF_EVA
    stat_df['cnf_non'] = CNF_NON
    stat_df['cnf_coupled'] = CNF_OPT
    stat_df['ext_cnf'] = EXT_CNF
    stat_df['ext_eva'] = EXT_EVA
    stat_df['ext_non'] = EXT_NON
    stat_df['ext_coupled'] = EXT_OPT
    # technology counts above: records where both technologies are feasible; feasibility-class counts:
    for key, values in ALL.items():
        stat_df[f'{key}_all'] = values
    stat_df['both_feasible'] = N_BOTH
    stat_df['only_nf_feasible'] = N_ONLY_NF
    stat_df['only_ext_feasible'] = N_ONLY_EXT
    stat_df['infeasible'] = IMP
    stat_df['0%_decision_boundary_weight'] = WEIGHT
    stat_df['0%_decision_boundary_bias'] = BIAS
    stat_df['avg_recovery_coupled_tertiary_cnf_cases'] = AVG_REC_CNF_OPT
    stat_df['avg_recovery_coupled_extraction_cases'] = AVG_REC_EXT_OPT
    stat_df['avg_area_coupled_tertiary_cnf_cases'] = AVG_AREA_CNF_OPT
    stat_df['avg_area_coupled_extraction_cases'] = AVG_AREA_EXT_OPT
    stat_df['avg_no_ternary_stages_cnf_coupled'] = AVG_N_CNF_OPT_TERNARY
    stat_df['membrane_GMT-oNF-2'] = GMTONF2
    stat_df['membrane_DM150'] = DM150
    stat_df['membrane_DM300'] = DM300
    stat_df['membrane_SS336'] = SS336
    stat_df['membrane_PMS600'] = PMS600
    stat_df['membrane_NF270'] = NF270
    stat_df['membrane_NF90'] = NF90
    stat_df['membrane_DM500'] = DM500
    stat_df['membrane_PBI'] = PBI

    stat_df['mean_EUR_gwp_reduction'] = EUR_GWP_RED
    stat_df['mean_USA_gwp_reduction'] = USA_GWP_RED
    stat_df['mean_IND_gwp_reduction'] = IND_GWP_RED
    stat_df['mean_CHN_gwp_reduction'] = CHN_GWP_RED

    stat_df['mean_EUR_cost_reduction'] = EUR_COST_RED
    stat_df['mean_USA_cost_reduction'] = USA_COST_RED
    stat_df['mean_IND_cost_reduction'] = IND_COST_RED
    stat_df['mean_CHN_cost_reduction'] = CHN_COST_RED

    stat_df['avg_recovery_increase'] = REC_INC
    stat_df['avg_highest_recovery'] = REC_MAX
    stat_df['avg_recovery_for_best'] = REC_BEST
    stat_df['avg_practical_e_heat_reference'] = AVG_PRA_REF_E_HEAT
    stat_df['avg_practical_recovery_reference'] = AVG_PRA_REF_REC
    stat_df['avg_practical_e_heat_optimal'] = AVG_PRA_OPT_E_HEAT
    stat_df['avg_practical_e_electricity_optimal'] = AVG_PRA_OPT_E_ELEC
    stat_df['avg_practical_recovery_optimal'] = AVG_PRA_OPT_REC
    stat_df['boundary_cv_score_0%'] = CV_SCORES
    stat_df['boundary_test_score_0%'] = TEST_SCORES
    stat_df.to_csv(output_path)
