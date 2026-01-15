import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV
import numpy as np
import pickle

def scale_and_cv_fit_kde(data,min_bandwidth,max_bandwidth):

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    bandwidths = np.linspace(min_bandwidth, max_bandwidth, 10)

    # Leave one out cross-validation
    grid_search = GridSearchCV(
        KernelDensity(kernel='gaussian'),
        {'bandwidth': bandwidths},
        cv=data_scaled.shape[0],
        n_jobs=-1
    )

    grid_search.fit(data_scaled)

    best_bandwidth = grid_search.best_params_['bandwidth']
    print("Best Bandwidth:", best_bandwidth)

    final_kde = KernelDensity(bandwidth=best_bandwidth, kernel='gaussian')
    final_kde.fit(data_scaled)

    return final_kde, scaler, best_bandwidth


def keep_sample(sample):
    if sample[0,0] < -10 or sample[0,2] < 0 or sample[0,5] < 0:
        return False
    else:
        return True


def kde_sampling(kde, scaler, num_samples):
    samples = []
    samples_unscaled = []
    while len(samples) < num_samples:
        no_samples_per_iteration = 1
        sample = kde.sample(no_samples_per_iteration)
        sample_unscaled = scaler.inverse_transform(sample)
        if keep_sample(sample_unscaled):
            samples_unscaled.append(sample_unscaled)
            samples.append(sample)

    samples_unscaled = np.vstack(samples_unscaled)
    samples = np.vstack(samples)
    return samples_unscaled, samples


def evaluate_kde(kde,point_to_evaluate):
    '''
    Point has to be 2D array
    '''
    point_to_evaluate = np.array(point_to_evaluate)
    log_density = kde.score_samples(point_to_evaluate)
    density = np.exp(log_density)
    return density


def grid_evaluate_kde(kde):
    # Define grid
    grid_resolution = 100
    x = np.linspace(-3, 3, grid_resolution)
    y = np.linspace(-3, 3, grid_resolution)
    # For higher dimensions, you can use np.meshgrid to create the grid
    # Evaluate KDE at each point
    X, Y = np.meshgrid(x, y)
    positions = np.vstack([X.ravel(), Y.ravel()])  # Adjust dimensions as per your data
    Z = np.exp(kde.score_samples(positions.T))
    Z = Z.reshape(X.shape)
    
    return Z


def dump_scaler_and_kde(kde_model,scaler,path_and_name):
    with open(path_and_name+'_kde_model.pkl', 'wb') as f:
        pickle.dump(kde_model, f)

    with open(path_and_name+'_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)


def load_scaler_and_kde(path_and_name):
    with open(path_and_name+'_kde_model.pkl', 'rb') as f:
        kde_model = pickle.load(f)

    with open(path_and_name+'_scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    return kde_model, scaler

#### TERNARY DATASET TRANSFORMATIONS ######################################

def sort_and_save(sol,mem,main_df):
    n = len(main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['solute_smiles'].unique())
    length = int((n*n-n)/2)

    membrane_col = [mem] * length
    solvent_col = [sol] * length
    solute_smiles1 = []
    solute_smiles2 = []
    rejection1_col = np.zeros(length)
    rejection2_col = np.zeros(length)
    rejection1_for_calc_col = np.zeros(length)
    rejection2_for_calc_col = np.zeros(length)
    solute_logp1_col = np.zeros(length)
    solute_logp2_col = np.zeros(length)
    solute_permeance1_col = np.zeros(length)
    solute_permeance2_col = np.zeros(length)
    solute_diffusivity1_col = np.zeros(length)
    solute_diffusivity2_col = np.zeros(length)
    solute_molar_volume1_col = np.zeros(length)
    solute_molar_volume2_col = np.zeros(length)
    solute_molar_mass1_col = np.zeros(length)
    solute_molar_mass2_col = np.zeros(length)
    solute1_logS_aq = np.zeros(length)
    solute2_logS_aq = np.zeros(length)
    solute1_logS_from_aq = np.zeros(length)
    solute2_logS_from_aq = np.zeros(length)
    solute1_logK = np.zeros(length)
    solute2_logK = np.zeros(length)
    solute1_logK_aq = np.zeros(length)
    solute2_logK_aq = np.zeros(length)

    res_df = pd.DataFrame(membrane_col,columns=['membrane'])
    res_df['solvent'] = solvent_col

    done = []
    i = 0
    for s1 in main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['solute_smiles']:
        for s2 in main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['solute_smiles']:
            new = True
            if s1 == s2:
                continue
            if ((s1,s2) in done) or ((s2,s1) in done):
                new = False
            if new:
                solute_smiles1.append(s1)
                solute_smiles2.append(s2)
                rejection1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['rejection'].mean()
                rejection2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['rejection'].mean()
                rejection1_for_calc_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['rejection_for_calculation'].mean()
                rejection2_for_calc_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['rejection_for_calculation'].mean()
                solute_logp1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_logP_from_smiles'].mean()
                solute_logp2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_logP_from_smiles'].mean()
                solute_permeance1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_permeance'].mean()
                solute_permeance2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_permeance'].mean()
                solute_diffusivity1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_diffusivity_from_smiles'].mean()
                solute_diffusivity2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_diffusivity_from_smiles'].mean()
                solute_molar_volume1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_molar_volume'].mean()
                solute_molar_volume2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_molar_volume'].mean()
                solute_molar_mass1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_molar_mass'].mean()
                solute_molar_mass2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_molar_mass'].mean()
                solute1_logS_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logS_aq_298 [log10(mol/L)]'].mean()
                solute2_logS_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logS_aq_298 [log10(mol/L)]'].mean()
                solute1_logS_from_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logS_298_from_aq [log10(mol/L)]'].mean()
                solute2_logS_from_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logS_298_from_aq [log10(mol/L)]'].mean()
                solute1_logK[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logK_298 [log10(-)]'].mean()
                solute2_logK[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logK_298 [log10(-)]'].mean()
                solute1_logK_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logK_aq_298 [log10(-)]'].mean()
                solute2_logK_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logK_aq_298 [log10(-)]'].mean()
                done.append((s1,s2))
                i += 1

    res_df['solute1_smiles'] = solute_smiles1
    res_df['solute2_smiles'] = solute_smiles2
    res_df['solute1_rejection'] = rejection1_col
    res_df['solute2_rejection'] = rejection2_col
    res_df['solute1_rejection_calculation'] = rejection1_for_calc_col
    res_df['solute2_rejection_calculation'] = rejection2_for_calc_col
    res_df['solute1_logp'] = solute_logp1_col
    res_df['solute2_logp'] = solute_logp2_col
    res_df['solute1_permeance'] = solute_permeance1_col
    res_df['solute2_permeance'] = solute_permeance2_col
    res_df['solute1_diffusivity'] = solute_diffusivity1_col
    res_df['solute2_diffusivity'] = solute_diffusivity2_col
    res_df['solute1_molar_volume'] = solute_molar_volume1_col
    res_df['solute2_molar_volume'] = solute_molar_volume2_col
    res_df['solute1_molar_mass'] = solute_molar_mass1_col
    res_df['solute2_molar_mass'] = solute_molar_mass2_col
    res_df['solute1_logS_aq'] = solute1_logS_aq
    res_df['solute2_logS_aq'] = solute2_logS_aq
    res_df['solute1_logS_from_aq'] = solute1_logS_from_aq
    res_df['solute2_logS_from_aq'] = solute2_logS_from_aq
    res_df['solute1_logK'] = solute1_logK
    res_df['solute2_logK'] = solute2_logK
    res_df['solute1_logK_aq'] = solute1_logK_aq
    res_df['solute2_logK_aq'] = solute2_logK_aq
    res_df.to_csv('data/nf10k_data_for_ternary_separations/'+sol+'_'+mem+'_data.csv')


def update_data(sol,mem,main_df):
    alter_name = {
        'Ethanol': 'Ethanol',
        'Heptane': 'Heptane',
        'Water': 'Water',
        'Ethyl acetate': 'Ethyl acetate',
        'Methanol': 'Methanol',
        'Hexane': 'Hexane',
        'Acetonitrile': "Acetonitrile",
        'Acetone': "Acetone",
        'Dimethylformamide': 'Dimethyl formamide',
        'Dichloromethane': 'Dichloromethane',
        '2-Methyltetrahydrofuran': '2-Methyltetrahydrofuran',
        'Toluene': 'Toluene',
        'Isopropanol': '2-propanol',
        'Dimethylacetamide': 'Dimethylacetamide',
        'Methyl ethyl ketone': 'Methyl ethyl ketone',
        'Methyl tert-butyl ether': 'Methyl tert butyl ether',
        'Acetonitrile': 'Acetonitrile',
        'Tetrahydrofuran': 'Tetrahyrofuran',
        'Cyclohexane': 'Cyclohexane'
    }

    data_raw_df = pd.read_csv('data/data_template/'+alter_name[sol]+'_'+mem+'_energy.csv')
    data_df = data_raw_df[['solute_smiles1', 'solute_smiles2']]
    length = data_df['solute_smiles1'].size

    n = len(main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem)]['solute_smiles'].unique())
    length2 = int((n*n-n)/2)

    if length != length2:
        print('Size discrepancy!')

    membrane_col = [mem] * length
    solvent_col = [sol] * length
    rejection1_col = np.zeros(length)
    rejection2_col = np.zeros(length)
    rejection1_for_calc_col = np.zeros(length)
    rejection2_for_calc_col = np.zeros(length)
    solute_logp1_col = np.zeros(length)
    solute_logp2_col = np.zeros(length)
    solute_permeance1_col = np.zeros(length)
    solute_permeance2_col = np.zeros(length)
    solute_diffusivity1_col = np.zeros(length)
    solute_diffusivity2_col = np.zeros(length)
    solute_molar_volume1_col = np.zeros(length)
    solute_molar_volume2_col = np.zeros(length)
    solute_molar_mass1_col = np.zeros(length)
    solute_molar_mass2_col = np.zeros(length)
    solute1_logS_aq = np.zeros(length)
    solute2_logS_aq = np.zeros(length)
    solute1_logS_from_aq = np.zeros(length)
    solute2_logS_from_aq = np.zeros(length)
    solute1_logK = np.zeros(length)
    solute2_logK = np.zeros(length)
    solute1_logK_aq = np.zeros(length)
    solute2_logK_aq = np.zeros(length)

    res_df = pd.DataFrame(membrane_col,columns=['membrane'])
    res_df['solvent'] = solvent_col

    for i, row in data_df.iterrows():
        print(i)
        s1 = row['solute_smiles1']
        s2 = row['solute_smiles2']
        rejection1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['rejection'].mean()
        rejection2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['rejection'].mean()
        rejection1_for_calc_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['rejection_for_calculation'].mean()
        rejection2_for_calc_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['rejection_for_calculation'].mean()
        solute_logp1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_logP_from_smiles'].mean()
        solute_logp2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_logP_from_smiles'].mean()
        solute_permeance1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_permeance'].mean()
        solute_permeance2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_permeance'].mean()
        solute_diffusivity1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_diffusivity_from_smiles'].mean()
        solute_diffusivity2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_diffusivity_from_smiles'].mean()
        solute_molar_volume1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_molar_volume'].mean()
        solute_molar_volume2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_molar_volume'].mean()
        solute_molar_mass1_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['solute_molar_mass'].mean()
        solute_molar_mass2_col[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['solute_molar_mass'].mean()
        solute1_logS_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logS_aq_298 [log10(mol/L)]'].mean()
        solute2_logS_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logS_aq_298 [log10(mol/L)]'].mean()
        solute1_logS_from_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logS_298_from_aq [log10(mol/L)]'].mean()
        solute2_logS_from_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logS_298_from_aq [log10(mol/L)]'].mean()
        solute1_logK[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logK_298 [log10(-)]'].mean()
        solute2_logK[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logK_298 [log10(-)]'].mean()
        solute1_logK_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s1)]['logK_aq_298 [log10(-)]'].mean()
        solute2_logK_aq[i] = main_df[(main_df['solvent'] == sol) & (main_df['membrane'] == mem) & (main_df['solute_smiles'] == s2)]['logK_aq_298 [log10(-)]'].mean()

    res_df['solute1_rejection'] = rejection1_col
    res_df['solute2_rejection'] = rejection2_col
    res_df['solute1_rejection_calculation'] = rejection1_for_calc_col
    res_df['solute2_rejection_calculation'] = rejection2_for_calc_col
    res_df['solute1_logp'] = solute_logp1_col
    res_df['solute2_logp'] = solute_logp2_col
    res_df['solute1_permeance'] = solute_permeance1_col
    res_df['solute2_permeance'] = solute_permeance2_col
    res_df['solute1_diffusivity'] = solute_diffusivity1_col
    res_df['solute2_diffusivity'] = solute_diffusivity2_col
    res_df['solute1_molar_volume'] = solute_molar_volume1_col
    res_df['solute2_molar_volume'] = solute_molar_volume2_col
    res_df['solute1_molar_mass'] = solute_molar_mass1_col
    res_df['solute2_molar_mass'] = solute_molar_mass2_col
    res_df['solute1_logS_aq'] = solute1_logS_aq
    res_df['solute2_logS_aq'] = solute2_logS_aq
    res_df['solute1_logS_from_aq'] = solute1_logS_from_aq
    res_df['solute2_logS_from_aq'] = solute2_logS_from_aq
    res_df['solute1_logK'] = solute1_logK
    res_df['solute2_logK'] = solute2_logK
    res_df['solute1_logK_aq'] = solute1_logK_aq
    res_df['solute2_logK_aq'] = solute2_logK_aq
    res_df.to_csv('data/nf10k_data_for_ternary_separations/'+sol+'_'+mem+'_data.csv')