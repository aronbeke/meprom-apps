import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
import math
from matplotlib.patches import Patch
import seaborn as sns
import model.energetics

def solute_concentration_plot(c,Origin,Destination,Separation_type,Separation):
    sol = c[0]
    mem = c[1]
    file_df = pd.read_csv(Origin+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".csv")

    avg_e_eva = file_df['evap_energy'].mean()
    avg_rec_eva = 1
    avg_e_opt_eva = file_df['coupled_evap_energy'].mean()
    avg_e_opt_cnf = file_df['coupled_nf_energy'].mean()
    avg_rec_opt = file_df['coupled_recovery'].mean()
    practicals = (avg_e_eva,avg_rec_eva,avg_e_opt_eva,avg_e_opt_cnf,avg_rec_opt)

    cnf = len(file_df[file_df['best_configuration']=='nanofiltration'])
    eva = len(file_df[file_df['best_configuration']=='evaporation'])
    opt = len(file_df[file_df['best_configuration']=='coupled'])
    inseparable = len(file_df[(file_df['best_configuration']=='nan')])
    if cnf + eva + opt + inseparable != len(file_df['solute_calculated_rejection']):
        print('Count error')
    res = (cnf,eva,opt,inseparable)

    fig, ax = plt.subplots(2, 2, figsize=(7.1,5),sharex=False,sharey = False,tight_layout=True, gridspec_kw={'height_ratios': [1, 1]})

    size = 0.3

    # cmap = plt.colormaps["tab20c"]
    # outer_colors = cmap(np.arange(2)*4)
    # inner_colors = cmap([1, 2, 3, 5,6,7])

    cmap = plt.colormaps["npg_nrc"]
    colors = cmap([1,0,2])
    grey = [0.83,0.83,0.83,1]
    colors = np.vstack([colors, grey])

    autopct = lambda v: f'{v:.0f}%' if v > 1 else None
    patches, texts, _ = ax[0,0].pie(res, radius=0.7, colors=colors,wedgeprops=dict(width=size, edgecolor='w'), autopct = autopct, pctdistance=0.8, labels=['CNF','Evaporation','CNF and Evaporation (NES)','Inseparable'])
    for i, patch in enumerate(patches):
        texts[i].set_color(patch.get_facecolor())

    if sol == 'Methyl tert butyl ether':
        sol_text = 'MTBE'
    elif sol == '2-Methyltetrahydrofuran':
        sol_text = 'MeTHF'
    elif sol == 'Dimethylformamide':
        sol_text = 'DMF'
    else:
        sol_text = sol
    ax[0,0].text(0, +0.07, sol_text ,horizontalalignment='center',fontweight='normal')
    ax[0,0].text(0, -0.07, mem ,horizontalalignment='center',fontweight='normal')

    ax[0,0].set(aspect="equal")

    E_WIN = file_df['energy_reduction']
    length = E_WIN.size

    # STATISTICS
    cnf_win_len = len(file_df[(file_df['best_configuration']=='nanofiltration')])
    opt_win_len = len(file_df[(file_df['best_configuration']=='coupled')])
    rec_cnf = np.zeros(cnf_win_len)
    rec_opt = np.zeros(opt_win_len)
    n_cnf = np.zeros(cnf_win_len)
    n_opt = np.zeros(opt_win_len)

    i = 0
    j = 0
    l = 0
    for _ in file_df['solute_calculated_rejection']:
        if file_df['best_configuration'].iloc[i] == 'nanofiltration':
            rec_cnf[j] = file_df['nf_recovery'].iloc[i]
            n_cnf[j] = file_df['nf_no_stages'].iloc[i]
            j += 1
        elif file_df['best_configuration'].iloc[i] == 'coupled':
            rec_opt[l] = file_df['coupled_recovery'].iloc[i]
            n_opt[l] = file_df['coupled_no_stages'].iloc[i]
            l += 1
        i += 1
    
    #rec_array = np.transpose(np.concatenate(([avg_rec_cnf_opt],[avg_rec_ext_opt])))
    #rec_df = pd.DataFrame(rec_array, columns = ['CNF','EXT'])
    if len(rec_cnf) != 0:
        h_rc= 1.06 * np.std(rec_cnf) * (len(rec_cnf) ** (- 1 / 5))
        sns.kdeplot(ax=ax[0,1],data=rec_cnf,fill=True, common_norm=False,color=cmap(1),alpha=.5, linewidth=1, bw=h_rc, clip = (0,1),label='CNF recovery')
    if len(rec_opt) != 0:
        h_ro= 1.06 * np.std(rec_opt) * (len(rec_opt) ** (- 1 / 5))
        sns.kdeplot(ax=ax[0,1],data=rec_opt,fill=True, common_norm=False, color=cmap(2),alpha=.5, linewidth=1, bw=h_ro, clip = (0,1),label='NES recovery')
    ax[0,1].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    ax[0,1].set(xlabel='Recovery (–)')
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_ret,fill=True, common_norm=False,color=cmap(0),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_per,fill=True, common_norm=False, color=cmap(1),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_opt_con,fill=True, common_norm=False,color=cmap(2),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_ext_opt_con,fill=True, common_norm=False, color=cmap(3),alpha=.5, linewidth=1)
    d = 1

    if len(n_cnf) != 0:
        left_of_first_bin = n_cnf.min() - float(d)/2
        right_of_last_bin = n_cnf.max() + float(d)/2
        ax[1,0].hist(x=n_cnf, histtype='stepfilled', alpha=0.5, color=cmap(1),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='CNF')

    if len(n_opt) != 0:
        left_of_first_bin = n_opt.min() - float(d)/2
        right_of_last_bin = n_opt.max() + float(d)/2
        ax[1,0].hist(x=n_opt, histtype='stepfilled', alpha=0.5, color=cmap(2),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='NES')

    #h_E= 1.06 * np.std(E_WIN) * (len(E_WIN) ** (- 1 / 5))
    #E_WIN_FILT = np.setdiff1d(E_WIN, [0, 100])
    # sns.kdeplot(ax=ax[1,1],data=E_WIN,fill=True, common_norm=False, color=cmap(0),alpha=.5, linewidth=1, bw_adjust = 1, clip=(0,100), label='Energy reduction')
    # sns.kdeplot(ax=ax[1,1],data=E_WIN2,fill=True, common_norm=False, color=cmap(1),alpha=.5, linewidth=1, bw_adjust = 1, clip=(0,100), label='Energy reduction (CNF over EVA)')

    ax[1,1].hist(E_WIN, bins=20, color=cmap(0), label='Energy reduction',alpha=.5)
    ax[1,1].set(ylabel='Number of separations (–)')

    # textstr = '\n'.join((
    #     r'Practically 100% %.2f$' % (hundred_percent, ),
    #     r'Practically 0% %.2f$' % (zero_percent, )))

    # these are matplotlib.patch.Patch properties
    #props = dict(facecolor='wheat', alpha=0.5)


    ax[1,0].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    #ax[1,1].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    ax[1,1].set(xlabel='Specific energy demand reduction (–)')
    ax[1,0].set(xlim=(0,10),xlabel='Number of stages (–)',ylabel='Number of separations (–)')
    count = 0
    sum = 0
    for i in E_WIN:
        if np.isnan(i) == False:
            sum += i
            count += 1
    E_WIN_mean = sum/count
    count = 0
    sum = 0

    plotlabels = ['a', 'b', 'c', 'd']
    for current_ax, label in zip(ax.flat, plotlabels):
        current_ax.text(0.05, 0.95, label, transform=current_ax.transAxes, fontsize=7, fontweight='bold', va='top', ha='right')


    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".png",dpi=300)
    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".svg",dpi=300)
    return res, practicals, E_WIN_mean, length, rec_cnf.mean(), rec_opt.mean(), n_cnf.mean(), n_opt.mean()


def solvent_recovery_plot(c,Origin,Destination,Separation_type,Separation):
    sol = c[0]
    mem = c[1]
    file_df = pd.read_csv(Origin+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".csv")

    e_opt_eva = np.zeros(len(file_df))
    e_opt_nf = np.zeros(len(file_df))
    rec_opt = np.zeros(len(file_df))
    for i in range(len(file_df)):
        if file_df['evap_energy'].iloc[i] > file_df['nf_energy'].iloc[i]:
            e_opt_eva[i] = 0
            e_opt_nf[i] = file_df['nf_energy'].iloc[i]
            rec_opt[i] = file_df['nf_recovery'].iloc[i]
        else:
            e_opt_eva[i] = file_df['evap_energy'].iloc[i]
            e_opt_nf[i] = 0
            rec_opt[i] = 1

    avg_e_eva = file_df['evap_energy'].mean()
    avg_rec_eva = 1
    avg_e_opt_eva = e_opt_eva.mean()
    avg_e_opt_nf = e_opt_nf.mean()
    avg_rec_opt = rec_opt.mean()
    practicals = (avg_e_eva,avg_rec_eva,avg_e_opt_eva,avg_e_opt_nf,avg_rec_opt)

    cnf = len(file_df[file_df['best_configuration']=='nanofiltration'])
    eva = len(file_df[file_df['best_configuration']=='evaporation'])
    inseparable = len(file_df[(file_df['best_configuration']=='nan')])
    if cnf + eva + inseparable != len(file_df['solute_calculated_rejection']):
        print('Count error')
    res = (cnf,eva,inseparable)

    fig, ax = plt.subplots(2, 2, figsize=(7.1,5),sharex=False,sharey = False,tight_layout=True, gridspec_kw={'height_ratios': [1, 1]})

    size = 0.3

    # cmap = plt.colormaps["tab20c"]
    # outer_colors = cmap(np.arange(2)*4)
    # inner_colors = cmap([1, 2, 3, 5,6,7])

    cmap = plt.colormaps["npg_nrc"]
    colors = cmap([1,0,])
    grey = [0.83,0.83,0.83,1]
    colors = np.vstack([colors, grey])

    autopct = lambda v: f'{v:.0f}%' if v > 1 else None
    patches, texts, _ = ax[0,0].pie(res, radius=0.7, colors=colors,wedgeprops=dict(width=size, edgecolor='w'), autopct = autopct, pctdistance=0.8, labels=['CNF','Evaporation','Inseparable'])
    for i, patch in enumerate(patches):
        texts[i].set_color(patch.get_facecolor())

    if sol == 'Methyl tert butyl ether':
        sol_text = 'MTBE'
    elif sol == '2-Methyltetrahydrofuran':
        sol_text = 'MeTHF'
    elif sol == 'Dimethylformamide':
        sol_text = 'DMF'
    else:
        sol_text = sol
    ax[0,0].text(0, +0.07, sol_text ,horizontalalignment='center',fontweight='normal')
    ax[0,0].text(0, -0.07, mem ,horizontalalignment='center',fontweight='normal')

    ax[0,0].set(aspect="equal")

    E_WIN = file_df['energy_reduction']
    length = E_WIN.size

    # STATISTICS
    cnf_win_len = len(file_df[(file_df['best_configuration']=='nanofiltration')])
    rec_cnf = np.zeros(cnf_win_len)
    n_cnf = np.zeros(cnf_win_len)

    i = 0
    j = 0
    l = 0
    for _ in file_df['solute_calculated_rejection']:
        if file_df['best_configuration'].iloc[i] == 'nanofiltration':
            rec_cnf[j] = file_df['nf_recovery'].iloc[i]
            n_cnf[j] = file_df['nf_no_stages'].iloc[i]
            j += 1
        i += 1
    
    #rec_array = np.transpose(np.concatenate(([avg_rec_cnf_opt],[avg_rec_ext_opt])))
    #rec_df = pd.DataFrame(rec_array, columns = ['CNF','EXT'])
    if len(rec_cnf) != 0:
        h_rc= 1.06 * np.std(rec_cnf) * (len(rec_cnf) ** (- 1 / 5))
        sns.kdeplot(ax=ax[0,1],data=rec_cnf,fill=True, common_norm=False,color=cmap(1),alpha=.5, linewidth=1, bw=h_rc, clip = (0,1),label='CNF recovery')
    ax[0,1].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    ax[0,1].set(xlabel='Recovery (–)')
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_ret,fill=True, common_norm=False,color=cmap(0),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_per,fill=True, common_norm=False, color=cmap(1),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_opt_con,fill=True, common_norm=False,color=cmap(2),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_ext_opt_con,fill=True, common_norm=False, color=cmap(3),alpha=.5, linewidth=1)
    d = 1

    if len(n_cnf) != 0:
        left_of_first_bin = n_cnf.min() - float(d)/2
        right_of_last_bin = n_cnf.max() + float(d)/2
        ax[1,0].hist(x=n_cnf, histtype='stepfilled', alpha=0.5, color=cmap(1),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='CNF')

    #h_E= 1.06 * np.std(E_WIN) * (len(E_WIN) ** (- 1 / 5))
    #E_WIN_FILT = np.setdiff1d(E_WIN, [0, 100])
    # sns.kdeplot(ax=ax[1,1],data=E_WIN,fill=True, common_norm=False, color=cmap(0),alpha=.5, linewidth=1, bw_adjust = 1, clip=(0,100), label='Energy reduction')
    # sns.kdeplot(ax=ax[1,1],data=E_WIN2,fill=True, common_norm=False, color=cmap(1),alpha=.5, linewidth=1, bw_adjust = 1, clip=(0,100), label='Energy reduction (CNF over EVA)')

    ax[1,1].hist(E_WIN, bins=20, color=cmap(0), label='Energy reduction',alpha=.5)
    ax[1,1].set(ylabel='Number of separations (–)')

    # textstr = '\n'.join((
    #     r'Practically 100% %.2f$' % (hundred_percent, ),
    #     r'Practically 0% %.2f$' % (zero_percent, )))

    # these are matplotlib.patch.Patch properties
    #props = dict(facecolor='wheat', alpha=0.5)


    ax[1,0].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    #ax[1,1].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    ax[1,1].set(xlabel='Specific energy demand reduction (–)')
    ax[1,0].set(xlim=(0,10),xlabel='Number of stages (–)',ylabel='Number of separations (–)')
    count = 0
    sum = 0
    for i in E_WIN:
        if np.isnan(i) == False:
            sum += i
            count += 1
    E_WIN_mean = sum/count
    count = 0
    sum = 0

    plotlabels = ['a', 'b', 'c', 'd']
    for current_ax, label in zip(ax.flat, plotlabels):
        current_ax.text(0.05, 0.95, label, transform=current_ax.transAxes, fontsize=7, fontweight='bold', va='top', ha='right')


    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".png",dpi=300)
    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".svg",dpi=300)
    return res, practicals, E_WIN_mean, length, rec_cnf.mean(), n_cnf.mean()


#############################################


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


def ternary_statistics(c,Origin,Separation_type,Separation):
    sol = c[0]
    mem = c[1]
    file_df = pd.read_csv(Origin+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".csv")


    # Determine extractor
    extractor = model.energetics.solvent_property('extractor',sol)

    if extractor == 'Heptane':
        logPhi_1 = 'solute1_solute_logPhi_heptane'
        logPhi_2 = 'solute2_solute_logPhi_heptane'
    elif extractor == 'Water':
        logPhi_1 = 'solute1_solute_logPhi_water'
        logPhi_2 = 'solute2_solute_logPhi_water'

    # Categorize separations
    # cnf_cnf = len(file_df[(file_df['best_configuration']=='nanofiltration-nanofiltration') & (file_df['best_ternary']=='nanofiltration') & (file_df['nf_coupled_energy'] != file_df['nf_coupled_ternary_energy'])])
    # cnf_eva = len(file_df[(file_df['best_configuration']=='nanofiltration-evaporation') & (file_df['best_ternary']=='nanofiltration') & (file_df['nf_coupled_energy'] != file_df['nf_coupled_ternary_energy'])])
    # cnf_mix = len(file_df[(file_df['best_configuration']=='nanofiltration-coupled') & (file_df['best_ternary']=='nanofiltration') & (file_df['nf_coupled_energy'] != file_df['nf_coupled_ternary_energy'])])
    # cnf_non = len(file_df[(file_df['nf_coupled_energy']==file_df['nf_coupled_ternary_energy']) & (file_df['best_ternary']=='nanofiltration')])
    # ext_cnf = len(file_df[(file_df['best_configuration']=='extraction-nanofiltration') & (file_df['best_ternary']=='extraction')])
    # ext_eva = len(file_df[(file_df['best_configuration']=='extraction-evaporation') & (file_df['best_ternary']=='extraction')])
    # ext_mix = len(file_df[(file_df['best_configuration']=='extraction-coupled') & (file_df['best_ternary']=='extraction')])
    # ext_non = len(file_df[(file_df['ext_coupled_energy']==0) & (file_df['best_ternary']=='extraction')])
    # inseparable = len(file_df[(file_df['best_ternary']=='none')])
    # res = (cnf_cnf,cnf_eva,cnf_mix,cnf_non,ext_cnf,ext_eva,ext_mix,ext_non,inseparable)

    cnf_cnf = len(file_df[(file_df['best_configuration']=='nanofiltration-nanofiltration') & (file_df['best_ternary']=='nanofiltration')])
    cnf_eva = len(file_df[(file_df['best_configuration']=='nanofiltration-evaporation') & (file_df['best_ternary']=='nanofiltration')])
    cnf_mix = len(file_df[(file_df['best_configuration']=='nanofiltration-coupled') & (file_df['best_ternary']=='nanofiltration')])
    cnf_non = len(file_df[(file_df['best_configuration']=='nanofiltration-none') & (file_df['best_ternary']=='nanofiltration')])
    ext_cnf = len(file_df[(file_df['best_configuration']=='extraction-nanofiltration') & (file_df['best_ternary']=='extraction')])
    ext_eva = len(file_df[(file_df['best_configuration']=='extraction-evaporation') & (file_df['best_ternary']=='extraction')])
    ext_mix = len(file_df[(file_df['best_configuration']=='extraction-coupled') & (file_df['best_ternary']=='extraction')])
    ext_non = len(file_df[(file_df['best_configuration']=='extraction-none') & (file_df['best_ternary']=='extraction')])
    inseparable = len(file_df[(file_df['best_ternary']=='none')])

    result_tuple = (cnf_cnf,cnf_eva,cnf_mix,cnf_non,ext_cnf,ext_eva,ext_mix,ext_non,inseparable)
    pie_values_array = np.array([[cnf_cnf, cnf_eva, cnf_mix, cnf_non], [ext_cnf, ext_eva, ext_mix, ext_non], [inseparable,0,0,0]])

    # Set filtered dataframe, calculate delta logPhi and log rej.sel.
    filtered_df = file_df[(file_df['solute1_solute_calculated_rejection']<1) & (file_df['solute2_solute_calculated_rejection']<1)]
    filtered_df.reset_index()
    length = len(filtered_df)

    DLOGP = abs(np.array(filtered_df[logPhi_1]) - np.array(filtered_df[logPhi_2]))
    REJSEL1 = np.array([np.divide((1 - np.array(filtered_df['solute1_solute_calculated_rejection'])),(1 - np.array(filtered_df['solute2_solute_calculated_rejection'])))])
    REJSEL2 = np.array([np.divide((1 - np.array(filtered_df['solute2_solute_calculated_rejection'])),(1 - np.array(filtered_df['solute1_solute_calculated_rejection'])))])
    REJSELS = np.transpose(np.concatenate((REJSEL1,REJSEL2),axis=0))
    REJSEL = np.log10(np.max(REJSELS,axis=1))

    filtered = {
        'dlogphi' : DLOGP,
        'rejsel' : REJSEL,
        'length' : length
    }

    ### STATISTICS #############

    E_WIN_FILTERED = np.array(filtered_df['energy_reduction'])
    for i in range(length):
        if E_WIN_FILTERED[i] < 0:
            E_WIN_FILTERED[i] = 0
        if math.isnan(E_WIN_FILTERED[i]) and filtered_df['ext_evap_energy'].iloc[i] == float('inf'):
            E_WIN_FILTERED[i] = 1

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
    e = np.transpose(np.array([E_WIN_FILTERED]))
    e2 = np.transpose(np.array([win2]))

    CLASS_ARRAY = np.concatenate((x,y,e,e2),axis=1)

    class_df = pd.DataFrame(CLASS_ARRAY,columns=['X','Y','E','E2'])
    sampled_df = class_df[(class_df['X'] <= x_limit) & (class_df['Y'] <= y_limit)]
    sampled_length = len(sampled_df['X'])
    try:
        wei90, bia90, cv_score90, test_score90 = class_for_energy(sampled_df['X'].to_numpy(),sampled_df['Y'].to_numpy(),sampled_df['E'].to_numpy(),sampled_length)
        wei0, bia0, cv_score0, test_score0 = class_for_energy(sampled_df['X'].to_numpy(),sampled_df['Y'].to_numpy(),sampled_df['E2'].to_numpy(),sampled_length)
    except:
        wei90 = 0
        bia90 = 0
        cv_score90 = 0
        test_score90 = 0
        wei0 = 0
        bia0 = 0
        cv_score0 = 0
        test_score0 = 0

    scores_return = [cv_score0, test_score0, cv_score90, test_score90]

    ### PRACTICAL STATISTICS ################

    practical_df = file_df[file_df['ext_evap_energy']!=float('inf')]
    practical_length = len(practical_df['solute1_solute_calculated_rejection'])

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
    
    energies = {}
    mean_recoveries = {}
    mean_areas = {}
    mean_no_stages = {}
    recoveries = {}
    areas = {}
    no_stages = {}

    energies['mean'] = mean_energy
    energies['array'] = E_WIN
    energies['array2'] = E_WIN_FILTERED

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

    E_array, E2_array, X_array, Y_array = sampled_df['E'].to_numpy(), sampled_df['E2'].to_numpy(), sampled_df['X'].to_numpy(), sampled_df['Y'].to_numpy()

    classification = {
        'weight90' : wei90,
        'bias90' : bia90,
        'weight0' : wei0,
        'bias0' : bia0,
        'e_array' : E_array,
        'e_array2' : E2_array,
        'x_array' : X_array,
        'y_array' : Y_array,
        'scores' : scores_return,
        'x_limit' : x_limit,
        'y_limit' : y_limit

    }

    return result_tuple, practicals, filtered, energies, mean_recoveries, mean_areas, mean_no_stages, recoveries, areas, no_stages, classification, pie_values_array


def ternary_plot(c,Origin,Destination,Separation_type,Separation):
    sol = c[0]
    mem = c[1]
    file_df = pd.read_csv(Origin+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".csv")
    result_tuple, practicals, filtered, energies, mean_recoveries, mean_areas, mean_no_stages, recoveries, areas, no_stages, classification, pie_values_array = ternary_statistics(c,Origin,Separation_type,Separation)

    E_WIN = energies['array']

    fig, ax = plt.subplots(3, 2, figsize=(7.1,8.7),sharex=False,sharey = False,tight_layout=False, gridspec_kw={'height_ratios': [1, 1, 1]})

    size = 0.3
    vals = pie_values_array

    # cmap = plt.colormaps["tab20c"]
    # outer_colors = cmap(np.arange(2)*4)
    # inner_colors = cmap([1, 2, 3, 5,6,7])

    cmap = plt.colormaps["npg_nrc"]
    outer_colors = cmap([1,0])
    inner_colors = cmap([1,1,1,1,0,0,0,0])
    inner_colors[0][3] = 0.75
    inner_colors[1][3] = 0.5
    inner_colors[2][3] = 0.25
    inner_colors[3] = [0.83,0.83,0.83,1]
    inner_colors[4][3] = 0.75
    inner_colors[5][3] = 0.5
    inner_colors[6][3] = 0.25
    inner_colors[7] = [0.83,0.83,0.83,1]
    grey = [0.83,0.83,0.83,1]
    inner_colors = np.vstack([inner_colors, grey])
    outer_colors = np.vstack([outer_colors, grey])

    autopct = lambda v: f'{v:.0f}%' if v > 3 else None
    patches, texts, _ = ax[0,0].pie(vals.sum(axis=1), radius=1, colors=outer_colors,wedgeprops=dict(width=size, edgecolor='w'), autopct = autopct, pctdistance=0.85, labels=['Ternary CNF','Extraction','Inseparable'])
    for i, patch in enumerate(patches):
        texts[i].set_color(patch.get_facecolor())

    autopct = lambda v: f'{v:.0f}%' if v > 3 else None
    ax[0,0].pie(vals.flatten()[:-2], radius=1-size, colors=inner_colors, wedgeprops=dict(width=size, edgecolor='w'), autopct=autopct, pctdistance=0.75)
    #labels =['CNF','Evaporation','Mix','CNF','Evaporation','Mix']
    #ax[0,0].legend()

    legend_elements = [Patch(facecolor=inner_colors[0],label='Binary CNF'),Patch(facecolor=inner_colors[4],label='Binary CNF'),
                       Patch(facecolor=inner_colors[1],label='EVA'),Patch(facecolor=inner_colors[5],label='EVA'),
                       Patch(facecolor=inner_colors[2],label='NES'),Patch(facecolor=inner_colors[6],label='NES'),
                       Patch(facecolor=inner_colors[3],label='None'),Patch(facecolor=inner_colors[7],label='None')]
    
    # legend_elements = [Patch(facecolor=grey_3,label='CNF'),Patch(facecolor=grey_2,label='EVA'),Patch(facecolor=grey_1,label='NES')]
    
    ax[0,0].legend(handles=legend_elements,loc='upper center',fontsize = 7,bbox_to_anchor=(0.5, -0.05), ncol=4)
    #labels =['CNF','Evaporation','Mix','CNF','Evaporation','Mix']
    #ax[0,0].legend()
    if sol == 'Methyl tert butyl ether':
        sol_text = 'MTBE'
    elif sol == '2-Methyltetrahydrofuran':
        sol_text = 'MeTHF'
    elif sol == 'Dimethylformamide':
        sol_text = 'DMF'
    else:
        sol_text = sol
    ax[0,0].text(0, +0.07, sol_text ,horizontalalignment='center',fontweight='normal')
    ax[0,0].text(0, -0.07, mem ,horizontalalignment='center',fontweight='normal')

    ax[0,0].set(aspect="equal")

    area = 3  # 0 to 15 point radii

    bia0 = classification['bias0']
    bia90 = classification['bias90']
    wei0 = classification['weight0']
    wei90 = classification['weight90']

    try:
        x_points0 = np.linspace(0,classification['x_limit'])
        y_points0 = wei0 * x_points0 + bia0
        x_points90 = np.linspace(0,classification['x_limit'])
        y_points90 = wei90 * x_points90 + bia90
    except:
        pass

    aps = ax[0,1].scatter(classification['x_array'], classification['y_array'], s=area, c=classification['e_array'], alpha=0.5, cmap = 'npg_nrc_map')
    ax[0,1].set(xlim = (0,classification['x_limit']))
    ax[0,1].set(ylim = (0,classification['y_limit']))
    ax[0,1].set(xlabel='log(ϕ) (–)', ylabel='ΔlogΨ (–)')
    cbar = plt.colorbar(aps,ax=ax[0,1]) # title = 'Energy win (ext_eva to cnf_opt) '+sol+'-'+mem
    cbar.set_label('Specific energy demand reduction (–)', rotation=270, labelpad = 15)
    try:
        ax[0,1].plot(x_points90,y_points90,linestyle='dashed',color='k',linewidth = 1.5)
        ax[0,1].plot(x_points0,y_points0,color='k',linewidth = 1.5)

        if bia90 < 0 and bia0 < 0:
            equation_str = '0% energy reduction:\nlog(ϕ) > (ΔlogΨ+'+str(round(bia0,2))[1:]+')/'+str(round(wei0,2))+'\n'+'90% energy reduction:\nlog(ϕ) > (ΔlogΨ+'+str(round(bia90,2))[1:]+')/'+str(round(wei90,2))
        elif bia90 >= 0 and bia0 < 0:
            equation_str = '0% energy reduction:\nlog(ϕ) > (ΔlogΨ+'+str(round(bia0,2))[1:]+')/'+str(round(wei0,2))+'\n'+'90% energy reduction:\nlog(ϕ) > (ΔlogΨ-'+str(round(bia90,2))+')/'+str(round(wei90,2))
        elif bia90 < 0 and bia0 >= 0:
            equation_str = '0% energy reduction:\nlog(ϕ) > (ΔlogΨ-'+str(round(bia0,2))+')/'+str(round(wei0,2))+'\n'+'90% energy reduction:\nlog(ϕ) > (ΔlogΨ+'+str(round(bia90,2))[1:]+')/'+str(round(wei90,2))
        else:
            equation_str = '0% energy reduction:\nlog(ϕ) > (ΔlogΨ-'+str(round(bia0,2))+')/'+str(round(wei0,2))+'\n'+'90% energy reduction:\nlog(ϕ) > (ΔlogΨ-'+str(round(bia90,2))+')/'+str(round(wei90,2))
        ax[0,1].text(0.15, 0.95, equation_str,
                    transform=ax[0,1].transAxes, verticalalignment='top',fontsize=7,bbox = dict(facecolor = 'white', alpha = 0.85, edgecolor='none'))
    except:
        pass


    #rec_array = np.transpose(np.concatenate(([avg_rec_cnf_opt],[avg_rec_ext_opt])))
    #rec_df = pd.DataFrame(rec_array, columns = ['CNF','EXT'])

    if len(recoveries['nf_coupled']) != 0:
        h_rc= 1.06 * np.std(recoveries['nf_coupled']) * (len(recoveries['nf_coupled']) ** (- 1 / 5))
        sns.kdeplot(ax=ax[1,0],data=recoveries['nf_coupled'],fill=True, common_norm=False,color=cmap(1),alpha=.5, linewidth=1, bw=h_rc, clip = (0,1),label='CNF recovery')
    if len(recoveries['ext_coupled']) != 0:
        h_re= 1.06 * np.std(recoveries['ext_coupled']) * (len(recoveries['ext_coupled']) ** (- 1 / 5))
        sns.kdeplot(ax=ax[1,0],data=recoveries['ext_coupled'],fill=True, common_norm=False, color=cmap(0),alpha=.5, linewidth=1, bw=h_re, clip = (0,1),label='EXT recovery')
    ax[1,0].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    #ax[1,0].legend().get_frame().set_linewidth(0)
    ax[1,0].set(xlabel='Recovery (–)')
    ylimits_1_0 = ax[1,0].get_ylim()
    if ylimits_1_0[1] > 30:
        ax[1,0].set(ylim = (0,30))

    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_ret,fill=True, common_norm=False,color=cmap(0),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_sep_per,fill=True, common_norm=False, color=cmap(1),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_cnf_opt_con,fill=True, common_norm=False,color=cmap(2),alpha=.5, linewidth=1)
    # sns.kdeplot(ax=ax[1,1],data=n_ext_opt_con,fill=True, common_norm=False, color=cmap(3),alpha=.5, linewidth=1)
    d = 1

    if len(no_stages['nf_coupled (ternary)']) != 0:
        left_of_first_bin = no_stages['nf_coupled (ternary)'].min() - float(d)/2
        right_of_last_bin = no_stages['nf_coupled (ternary)'].max() + float(d)/2
        ax[2,0].hist(x=no_stages['nf_coupled (ternary)'], histtype='stepfilled', alpha=0.5, color=cmap(1),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='Ternary CNF')

    if len(no_stages['nf_coupled (binary)']) != 0:
        left_of_first_bin = no_stages['nf_coupled (binary)'].min() - float(d)/2
        right_of_last_bin = no_stages['nf_coupled (binary)'].max() + float(d)/2
        ax[2,1].hist(x=no_stages['nf_coupled (binary)'], histtype='stepfilled', alpha=0.5, color=cmap(2),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='CNF-NES - solute concentration')

    if len(no_stages['ext_coupled (binary)']) != 0:
        left_of_first_bin = no_stages['ext_coupled (binary)'].min() - float(d)/2
        right_of_last_bin = no_stages['ext_coupled (binary)'].max() + float(d)/2
        ax[2,1].hist(x=no_stages['ext_coupled (binary)'], histtype='stepfilled', alpha=0.5, color=cmap(3),bins=np.arange(left_of_first_bin, right_of_last_bin + d, d),label='EXT-NES - solute concentration')

    #h_E= 1.06 * np.std(E_WIN) * (len(E_WIN) ** (- 1 / 5))
    #E_WIN_FILT = np.setdiff1d(E_WIN, [0, 100])

    ax[1,1].hist(E_WIN, bins=20, color=cmap(2), label='Energy reduction')
    #sns.kdeplot(ax=ax[1,1],data=E_WIN,fill=True, common_norm=False, color=cmap(2),alpha=.5, linewidth=1, bw_adjust = 1, clip=(0,100), label='Energy reduction')

    no_100 = np.count_nonzero(E_WIN == 100)
    no_0 = np.count_nonzero(E_WIN == 0)
    no_total = E_WIN.size
    hundred_percent = round(100*no_100/no_total,1)
    zero_percent = round(100*no_0/no_total,1)

    textstr = 'Practically 100% reduction: '+str(hundred_percent)+'%\n'+'Practically 0% reduction: '+str(zero_percent)+'%'
    # textstr = '\n'.join((
    #     r'Practically 100% %.2f$' % (hundred_percent, ),
    #     r'Practically 0% %.2f$' % (zero_percent, )))

    # these are matplotlib.patch.Patch properties
    #props = dict(facecolor='wheat', alpha=0.5)

    # place a text box in upper left in axes coords
    # ax[1,1].text(0.05, 0.95, textstr, transform=ax[1,1].transAxes,
    #        verticalalignment='top',fontsize=7,bbox = dict(facecolor = 'white', alpha = 0.85, edgecolor='none'))

    #ax[1,1].legend()
    ax[1,1].set(xlabel='Specific energy demand reduction (–)',ylabel = 'Number of separations (–)')
    ax[2,0].set(xlim=(0,10),xlabel='Number of stages (–)',ylabel='Number of separations (–)')
    ax[2,1].set(xlim=(0,10),xlabel='Number of stages (–)',ylabel='Number of separations (–)')
    ax[2,0].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')
    #ax[2,0].legend().get_frame().set_linewidth(0)
    ax[2,1].legend(facecolor='white',fontsize=7,frameon=True,framealpha=0.85,edgecolor='white')

    plotlabels = ['a', 'b', 'c', 'd', 'e', 'f']
    for current_ax, label in zip(ax.flat, plotlabels):
        current_ax.text(0.05, 0.97, label, transform=current_ax.transAxes, fontsize=7, fontweight='bold', va='top', ha='right')

    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".png",dpi=300)
    plt.savefig(Destination+"/"+Separation_type+"/"+Separation+"_"+sol+"_"+mem+".svg",dpi=300)
    return result_tuple, practicals, filtered, energies, mean_recoveries, mean_areas, mean_no_stages, recoveries, areas, no_stages, classification, pie_values_array