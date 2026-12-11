import numpy as np
import pandas as pd
import math
import functools
from scipy.integrate import odeint
from scipy.optimize import fsolve
import rdkit.Chem
import rdkit.Chem.Crippen
import rdkit.Chem.AllChem
import rdkit.Chem.Descriptors

# ALL CONCENTRATIONS AND CONCENTRATION RATIOS ARE MOLAR CONCENTRATIONS AND RATIOS
# ALL SI


class SimulationError(Exception):
    '''Raised when a membrane node simulation does not converge to a finite solution.'''
    pass


def _is_nan(x):
    try:
        return bool(np.isnan(x))
    except (TypeError, ValueError):
        return False


### HARD-CODED DATA and PARAMETER INITIALIZATION

def initiate_separation_parameters(separation_type,solvent,permeance,heat_integration_efficiency,samples):
    '''
    Sample order: [['corrected_log10_solute_permeance','logS_298_from_aq [log10(mol/L)]','solute_molar_mass','logPhi_water','logPhi_heptane','solute_diffusivity_from_smiles']]
    Samples is a list, one or two numpy arrays
    '''
    pm = {
        'A': 40.0,  # m2,# module area
        'p0': 2e6, # Pa  # feed pressure
        'l_module': 0.97,  # m # module length
        'l_mesh': 0.00327,  # m # spacer mesh size
        'df': 0.00033,  # m # filament thickness
        'theta': 1.83259571,  # rad # spacer angle
        'n_env': 28, # number of envelopes
        'b_env': 0.85,  # m # envelope width
        'h': 0.0007,  # m # spacer height 
        'T': 298.15,  # K # node-model temperature (kept at the previous hard-coded value)
        'pump_eff': 0.85,  # pump efficiency
        'stage_cut': 0.75, # approx. stage cut on a separation stage
        'evap_eff': 2.6, # multiple-effect evaporator efficiency
        'n_elements': 3, # elements/modules per stage
        'solute_density': 1300, # kg/m3 assumed
        'nn': 10, # number of simulation nodes per module
        'R': [], # rejection
        'L': [], #m3/m2sPa # solute permeance
        'M': [], #kg/mol # solute molar mass
        'logPhi_water': [], # solute logP
        'logPhi_heptane': [], # solute logPhi (solvent/water)
        'nu': [], #m3/mol # solute molar volume 
        'solubility': [], # mol /m3
        'D': [], #m2/s # solute diffusivity
    }

    if separation_type == 'solvent_recovery':
        pm['solvent_recovery'] = True
    else:
        pm['solvent_recovery'] = False
    
    pm['P'] = permeance #m3/m2sPa
    pm['solvent'] = solvent
    pm['heat_integration_eff'] = heat_integration_efficiency

    sample_1 = samples[0].flatten().tolist()
    L_1 = np.power(10,sample_1[0]) + 1e-10
    pm['L'].append(L_1)
    pm['solubility'].append(np.power(10,sample_1[1])*1000)
    pm['M'].append(sample_1[2])
    pm['logPhi_water'].append(sample_1[3])
    pm['logPhi_heptane'].append(sample_1[4])
    pm['D'].append(sample_1[5])
    molar_volume1 = sample_1[2] / pm['solute_density']
    pm['nu'].append(molar_volume1)
    pm['R'].append(rejection_from_solute_permeance(L_1, molar_volume1, permeance, pm['p0']))

    if separation_type == 'solute_concentration' or separation_type == 'solvent_recovery':
        pm['ns'] = 1
    else:
        pm['ns'] = 2
        sample_2 = samples[1].flatten().tolist()
        L_2 = np.power(10,sample_2[0]) + 1e-10
        pm['L'].append(L_2)
        pm['solubility'].append(np.power(10,sample_2[1])*1000)
        pm['M'].append(sample_2[2])
        pm['logPhi_water'].append(sample_2[3])
        pm['logPhi_heptane'].append(sample_2[4])
        pm['D'].append(sample_2[5])
        molar_volume2 = sample_2[2] / pm['solute_density']
        pm['nu'].append(molar_volume2)
        pm['R'].append(rejection_from_solute_permeance(L_2, molar_volume2, permeance, pm['p0']))

    return pm


def initiate_separation_parameters_appdata(solvent,permeance,heat_integration_efficiency):
    '''
    Only impurity removal
    '''
    pm = {
        'A': 40.0,  # m2,# module area
        'p0': 3e6, # Pa  # feed pressure
        'l_module': 0.97,  # m # module length
        'l_mesh': 0.00327,  # m # spacer mesh size
        'df': 0.00033,  # m # filament thickness
        'theta': 1.83259571,  # rad # spacer angle
        'n_env': 28, # number of envelopes
        'b_env': 0.85,  # m # envelope width
        'h': 0.0007,  # m # spacer height 
        'T': 293.0,  # K # node-model temperature (consistent with appdata TEA inputs)
        'pump_eff': 0.85,  # pump efficiency
        'stage_cut': 0.75, # approx. stage cut on a separation stage
        'evap_eff': 2.6, # multiple-effect evaporator efficiency
        'n_elements': 3, # elements/modules per stage
        'solute_density': 1300, # kg/m3 assumed
        'nn': 10, # number of simulation nodes per module
        'max_concentration_stages': 6, # binary NF concentration cascade; more stages -> NF infeasible
        'concentration_grid': 'log', # candidate shift concentrations of the coupled NF + evaporation
        'concentration_model': 'branching', # 'branching' cascade or 'continuous' tapered train
        'operation_mode': 'semi-batch', # ternary NF -> binary NF concentration: 'semi-batch' or 'continuous'
        'R': [], # rejection
        'L': [], #m3/m2sPa # solute permeance
        'M': [], #kg/mol # solute molar mass
        'logPhi_water': [],
        'logPhi_heptane': [],
        'nu': [], #m3/mol # solute molar volume 
        'solubility': [], # mol /m3
        'D': [], #m2/s # solute diffusivity
    }
    
    pm['P'] = permeance #m3/m2sPa
    pm['solvent'] = solvent
    pm['heat_integration_eff'] = heat_integration_efficiency
    pm['ns'] = 2
    pm['solvent_recovery'] = False

    return pm


@functools.lru_cache(maxsize=None)
def _solvent_table(solvent_data_path):
    # read once per process; the table is not expected to change during a run
    return pd.read_csv(solvent_data_path)


@functools.lru_cache(maxsize=None)
def solvent_property(property,solvent,solvent_data_path='data/appdata/solvents_appcat.csv'):
    property_df = _solvent_table(solvent_data_path)
    return property_df[property_df['solvent'] == solvent][property].iloc[0]

def solvent_from_smiles(solvent):
    solvent_smiles = {
        'CCO': 'Ethanol',
        'CCCCCCC': 'Heptane',
        'O': 'Water',
        'CC(OCC)=O': 'Ethyl acetate',
        'CO': 'Methanol',
        'CCCCCC': 'Hexane',
        'N#CC': "Acetonitrile",
        'CC(C)=O': "Acetone",
        'O=CN(C)C': 'Dimethylformamide',
        'ClCCl': 'Dichloromethane',
        'CC1CCCO1': '2-Methyltetrahydrofuran',
        'CC1=CC=CC=C1': 'Toluene',
        'CC(O)C': 'Isopropanol',
        'CC(N(C)C)=O': 'Dimethylacetamide',
        'CC(CC)=O': 'Methyl ethyl ketone',
        'CC(C)(C)OC': 'Methyl tert-butyl ether',
        'CC#N': 'Acetonitrile',
        'C1CCCO1': 'Tetrahydrofuran',
        'C1CCCCC1': 'Cyclohexane'
    }
    return solvent_smiles[solvent]

### MOLECULAR CALCULATIONS #####################################################################


def logp_from_smiles(smiles):
    new_mol=rdkit.Chem.MolFromSmiles(smiles)
    val = rdkit.Chem.Crippen.MolLogP(new_mol)
    return val

def calculate_spherical_radius_from_smiles(smiles):
    mol = rdkit.Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    # Compute 3D coordinates
    mol = rdkit.Chem.AddHs(mol)
    rdkit.Chem.AllChem.EmbedMolecule(mol, rdkit.Chem.AllChem.ETKDG())
    rdkit.Chem.AllChem.UFFOptimizeMolecule(mol)

    volume = rdkit.Chem.AllChem.ComputeMolVolume(mol)

    radius = ((3 * volume) / (4 * np.pi))**(1/3)

    # returns radius in Angstrom
    return radius

def molar_mass_from_smiles(smiles):
    # return molar mass in kg/mol
    return rdkit.Chem.Descriptors.ExactMolWt(rdkit.Chem.MolFromSmiles(smiles)) / 1000

def diffusivity_from_smiles(smiles, viscosity, T=298):
    # Stokes-Einstein–Sutherland equation
    # returns m2/s if viscosity in Pa s

    kB = 1.380649e-23 # J⋅K−1 

    try:
        r = calculate_spherical_radius_from_smiles(smiles) * 1e-10 # m

        D = kB * T / (6 * np.pi * viscosity * r)
    except:
        print('Diffusivity exception')
        D = 1e-9 

    return D
    
def solute_permeance_from_rejection(rejection, molar_volume, solvent_permeance, dp, T=298):
    # neglecting osmotic pressure
    # SI units
    Rg = 8.314
    L = (solvent_permeance * dp * (1-rejection)) / (1 + np.exp((-molar_volume/(Rg*T))*dp) * (rejection - 1))
    return L

def rejection_from_solute_permeance(solute_permeance, molar_volume, solvent_permeance, dp, T=298):
    Rg = 8.314
    rejection = (solvent_permeance * dp + solute_permeance*(np.exp((-molar_volume/(Rg*T))*dp) - 1)) / (solvent_permeance * dp + solute_permeance*(np.exp((-molar_volume/(Rg*T))*dp)))
    return rejection

### MECHANISTIC MODEL EQUATIONS #############################################################################

def spiral_wound_mass_transfer(F0,D_list,h,rho,eta,l_mesh,df,theta,n_env,b_env):
    '''
    Calculates mass transfer coefficients
    '''

    V_sp = 0.5 * np.pi * (df**2) * l_mesh
    V_tot = (l_mesh**2) * h * np.sin(theta)
    epsilon = 1 - (V_sp/V_tot)
    S_vsp = 4 / df
    dh = (4*epsilon) / (2*(1/h) + (1-epsilon)*S_vsp)
    v = F0 / (b_env*h*epsilon*n_env)
    Re = (rho*v*dh)/eta

    k_list = []
    for D in D_list:
        Sc = eta/(rho*D)
        Sh = 0.065*(Sc ** 0.25)*(Re ** 0.875)
        k = (D*Sh)/dh
        k_list.append(k)

    return k_list


# Node solver settings (used by sd_mesh_module)
# Defaults reproduce the previous implementation's results exactly (lean residuals only).
NODE_SOLVER_LEGACY = False      # True: previous implementation only (csd_ternary_legacy, cold start)
NODE_SOLVER_JACOBIAN = False    # analytic Jacobian for fsolve: verified exact, results differ within
                                # solver tolerance (~1e-7), but no net speed-up observed
NODE_SOLVER_WARM_START = False  # initial guess from the previous node's solution. Not recommended:
                                # the node system can have multiple roots and a warm start can converge
                                # to a different one than the standard (cold) initial guess


def csd_ternary_legacy(p,args):
    '''
    Simulating one node with classical solution-diffusion
    Previous implementation, kept for reference / validation (see NODE_SOLVER_LEGACY).
    '''
    F0,c0_list,A,P,L_list,p0,pp,nu_list,k_list,ns,T = args

    Rg = 8.314

    Fr = p[0]
    Fp = p[1]
    cr_list = p[2:(2+ns)]
    cm_list = p[(2+ns):(2+2*ns)]
    cp_list = p[(2+2*ns):(2+3*ns)]

    cr, cm, cp, c0 = np.transpose(np.array(cr_list)), np.transpose(np.array(cm_list)), np.transpose(np.array(cp_list)), np.transpose(np.array(c0_list))
    L, nu, k = np.transpose(np.array(L_list)), np.transpose(np.array(nu_list)), np.transpose(np.array(k_list))

    netdp = (p0 - pp - Rg*T*(np.sum(cm) - np.sum(cp)))

    #####
    eq_flux = L * A * (cm - cp*np.exp((-(1/(Rg*T))*nu)*netdp)) - Fp* cp

    conc_pol = (cm - cp) - np.exp(np.divide((Fp/A),k))*(cr - cp)

    eq_solvent_flow = P * A * netdp - Fp

    eq_omb = Fr + Fp - F0

    eq_mb = F0*c0 - Fr*cr - Fp*cp
    ######

    eq = []
    eq.extend(eq_flux.ravel().tolist())
    eq.extend(conc_pol.ravel().tolist())
    eq.append(float(eq_solvent_flow))
    eq.append(float(eq_omb))
    eq.extend(eq_mb.ravel().tolist())

    return eq


def csd_ternary(p,args):
    '''
    Simulating one node with classical solution-diffusion: residuals of the node equations.
    Same equations as csd_ternary_legacy, with less overhead (c0, L, nu, k as numpy arrays).

    Unknowns p = [Fr, Fp, cr (ns), cm (ns), cp (ns)]
      netdp = p0 - pp - Rg*T*(sum(cm) - sum(cp))
      flux:        L*A*(cm - cp*exp(-nu*netdp/(Rg*T))) - Fp*cp = 0      (ns)
      conc. pol.:  (cm - cp) - exp(Fp/(A*k))*(cr - cp) = 0              (ns)
      solvent:     P*A*netdp - Fp = 0
      overall MB:  Fr + Fp - F0 = 0
      solute MB:   F0*c0 - Fr*cr - Fp*cp = 0                            (ns)
    '''
    F0,c0,A,P,L,p0,pp,nu,k,ns,T = args

    Rg = 8.314

    Fr = p[0]
    Fp = p[1]
    cr = p[2:(2+ns)]
    cm = p[(2+ns):(2+2*ns)]
    cp = p[(2+2*ns):(2+3*ns)]

    netdp = (p0 - pp - Rg*T*(cm.sum() - cp.sum()))

    eq = np.empty(3*ns+2)
    eq[:ns] = L * A * (cm - cp*np.exp((-(1/(Rg*T))*nu)*netdp)) - Fp* cp
    eq[ns:2*ns] = (cm - cp) - np.exp(np.divide((Fp/A),k))*(cr - cp)
    eq[2*ns] = P * A * netdp - Fp
    eq[2*ns+1] = Fr + Fp - F0
    eq[2*ns+2:] = F0*c0 - Fr*cr - Fp*cp
    return eq


def csd_ternary_jacobian(p,args):
    '''
    Analytic Jacobian of csd_ternary (rows: equations, columns: unknowns).
      d netdp / d cm_j = -Rg*T,  d netdp / d cp_j = +Rg*T
      E_i = exp(-nu_i*netdp/(Rg*T)) -> d E_i / d cm_j = nu_i*E_i,  d E_i / d cp_j = -nu_i*E_i
      G_i = exp(Fp/(A*k_i))         -> d G_i / d Fp = G_i/(A*k_i)
    '''
    F0,c0,A,P,L,p0,pp,nu,k,ns,T = args

    Rg = 8.314
    RgT = Rg*T

    Fr = p[0]
    Fp = p[1]
    cr = p[2:(2+ns)]
    cm = p[(2+ns):(2+2*ns)]
    cp = p[(2+2*ns):(2+3*ns)]

    netdp = (p0 - pp - RgT*(np.sum(cm) - np.sum(cp)))
    E = np.exp((-(1/RgT)*nu)*netdp)
    G = np.exp(np.divide((Fp/A),k))

    n = 3*ns+2
    J = np.zeros((n, n))
    idx = np.arange(ns)
    r_flux, r_pol, r_solv, r_omb, r_mb = idx, ns+idx, 2*ns, 2*ns+1, 2*ns+2+idx
    c_Fr, c_Fp, c_cr, c_cm, c_cp = 0, 1, 2+idx, 2+ns+idx, 2+2*ns+idx

    # flux_i = L_i*A*(cm_i - cp_i*E_i) - Fp*cp_i
    cross = (L*A*cp*nu*E)[:, None]           # coupling to every cm_j / cp_j through netdp
    J[r_flux, c_Fp] = -cp
    J[np.ix_(r_flux, c_cm)] = -cross
    J[r_flux, c_cm] += L*A
    J[np.ix_(r_flux, c_cp)] = cross
    J[r_flux, c_cp] += -L*A*E - Fp

    # pol_i = (cm_i - cp_i) - G_i*(cr_i - cp_i)
    J[r_pol, c_Fp] = -(G/(A*k))*(cr - cp)
    J[r_pol, c_cr] = -G
    J[r_pol, c_cm] = 1.0
    J[r_pol, c_cp] = G - 1.0

    # solvent = P*A*netdp - Fp
    J[r_solv, c_Fp] = -1.0
    J[r_solv, c_cm] = -P*A*RgT
    J[r_solv, c_cp] = P*A*RgT

    # omb = Fr + Fp - F0
    J[r_omb, c_Fr] = 1.0
    J[r_omb, c_Fp] = 1.0

    # mb_i = F0*c0_i - Fr*cr_i - Fp*cp_i
    J[r_mb, c_Fr] = -cr
    J[r_mb, c_Fp] = -cp
    J[r_mb, c_cr] = -Fr
    J[r_mb, c_cp] = -Fp

    return J


def _node_converged(sol, ier):
    return ier == 1 and np.all(np.isfinite(sol))


def _solve_node(cold_init, warm_init, args):
    '''
    Solves one node. Tries the fast solver (optionally warm-started), then falls back to the
    previous implementation (legacy residuals, finite-difference Jacobian, cold start).
    '''
    if not NODE_SOLVER_LEGACY:
        attempts = [cold_init]
        if NODE_SOLVER_WARM_START and warm_init is not None:
            attempts.insert(0, warm_init)
        for init in attempts:
            if NODE_SOLVER_JACOBIAN:
                sol, _, ier, msg = fsolve(csd_ternary, init, args=args, fprime=csd_ternary_jacobian, full_output=True)
            else:
                sol, _, ier, msg = fsolve(csd_ternary, init, args=args, full_output=True)
            if _node_converged(sol, ier):
                return sol

    sol, _, ier, msg = fsolve(csd_ternary_legacy, cold_init, args=args, full_output=True)
    if not _node_converged(sol, ier):
        raise SimulationError(f'Node simulation did not converge: {msg}')
    return sol


def _warm_start_init(prev_sol, prev_c0, F0_bin, c0_bin, ns):
    '''
    Initial guess for a node from the previous node's solution: same permeate flow and
    same concentration ratios (retentate, membrane, permeate) relative to the node feed.
    '''
    c0_bin = np.asarray(c0_bin, dtype=float)
    prev_c0 = np.asarray(prev_c0, dtype=float)
    Fp = prev_sol[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = [prev_sol[2+j*ns:2+(j+1)*ns] / prev_c0 for j in range(3)]
    defaults = [1.0, 1.1, 0.9]  # same factors as the cold start
    conc = []
    for ratio, default in zip(ratios, defaults):
        ratio = np.where(np.isfinite(ratio), ratio, default)
        conc.extend((c0_bin*ratio).tolist())
    return [F0_bin - Fp, Fp] + conc


def sd_mesh_module(parameters, constants):
    '''
    Simulating one separation module
    '''
    F0, c0, A, T, nn, ns, p0, pp = parameters
    L_list, nu_list, solubility_list, D_list, P, h, rho, l_module, eta, l_mesh, df,theta,n_env,b_env = constants

    k_list = spiral_wound_mass_transfer(F0,D_list,h,rho,eta,l_mesh,df,theta,n_env,b_env)

    if NODE_SOLVER_LEGACY:
        L_arg, nu_arg, k_arg = L_list, nu_list, k_list
    else:
        L_arg = np.asarray(L_list, dtype=float)
        nu_arg = np.asarray(nu_list, dtype=float)
        k_arg = np.asarray(k_list, dtype=float)

    A_bin = A / nn

    F0_bin = F0
    c0_bin = c0

    Cp_matrix = np.zeros((ns,nn))
    Fp_vector = np.zeros((nn,1))

    prev_sol, prev_c0 = None, None

    for i in range(nn):
        Fp_init = P*A_bin*(p0-pp)
        Fr_init = F0_bin - Fp_init
        cr_init = (np.array(c0_bin)).tolist()
        cm_init = (np.array(c0_bin)*1.1).tolist()
        cp_init = (np.array(c0_bin)*0.9).tolist()
        init = [Fr_init,Fp_init]
        init.extend(cr_init)
        init.extend(cm_init)
        init.extend(cp_init)

        warm_init = None
        if prev_sol is not None and NODE_SOLVER_WARM_START and not NODE_SOLVER_LEGACY:
            warm_init = _warm_start_init(prev_sol, prev_c0, F0_bin, c0_bin, ns)

        c0_arg = c0_bin if NODE_SOLVER_LEGACY else np.asarray(c0_bin, dtype=float)
        args = [F0_bin,c0_arg,A_bin,P,L_arg,p0,pp,nu_arg,k_arg,ns,T]
        sol = _solve_node(init, warm_init, args)

        Fr_bin = sol[0]
        Fp_bin = sol[1]
        cr_bin = sol[2:(2+ns)]
        cm_bin = sol[(2+ns):(2+2*ns)]
        cp_bin = sol[(2+2*ns):(2+3*ns)]
        cp = np.array(cp_bin)

        Cp_matrix[:,i] = cp.flatten()
        Fp_vector[i,0] = Fp_bin
        prev_sol, prev_c0 = sol, c0_bin
        F0_bin = Fr_bin
        c0_bin = cr_bin
    
    Fr = Fr_bin
    cr_final = cr_bin
    Fp = np.sum(Fp_vector)
    cp = (Cp_matrix @ Fp_vector) / Fp
    cp_final = cp.flatten() # flow-weighted mixed permeate concentration of the module

    els = {}
    els['Fr'] = Fr
    els['cr'] = cr_final
    els['F0'] = F0
    els['c0'] = c0
    els['p0'] = p0
    els['Fp'] = Fp
    els['cp'] = cp_final
    els['pp'] = pp
    return els


def sd_stage_sim(n_elements,parameters, constants):
    '''
    Simulating one separation stage consisting of n_elements modules
    '''
    F0, c_feed, A, T, nn, ns, p0, pp = parameters
    L_list, nu_list, solubility_list, D_list, P, h, rho, l_module, eta, l_mesh, df,theta,n_env,b_env = constants

    solutions = []
    stage_solutions = {}
    
    parameters = [F0, c_feed, A, T, nn, ns, p0, pp]
    els = sd_mesh_module(parameters, constants)
    solutions.append(els)

    for i in range(n_elements-1):
        parameters = [solutions[-1]['Fr'], solutions[-1]['cr'], A, T, nn, ns, p0, pp]
        els = sd_mesh_module(parameters, constants)
        solutions.append(els)

    Fp_final = sum(i['Fp'] for i in solutions)
    cp_final = []
    for i in range(len(c_feed)):
        cp_final.append(sum(j['Fp']*j['cp'][i] for j in solutions)/Fp_final)

    stage_solutions['Fr'] = solutions[-1]['Fr']
    stage_solutions['cr'] = solutions[-1]['cr']
    stage_solutions['F0'] = F0
    stage_solutions['c0'] = c_feed
    stage_solutions['p0'] = p0
    stage_solutions['Fp'] = Fp_final
    stage_solutions['cp'] = cp_final
    stage_solutions['pp'] = pp
    stage_solutions['elements'] = solutions
    return stage_solutions


#### NANOFILTRATION ENERGY CALCULATIONS ##############################################################################################


def check_concentration(c_actual, c_target, pm):
    '''
    Concentration target check
    '''
    if not pm['solvent_recovery']:
        return c_actual < c_target
    else:
        return c_actual > c_target


# Default stage limit of the binary NF concentration cascades (the appdata parameter set
# overrides it with pm['max_concentration_stages'])
MAX_CONCENTRATION_STAGES = 20


def simulate_binary_nf_cascade(c0, c_max, pm, index=0, permeate=False):
    '''
    Simulates a binary NF cascade (retentate or permeate product) stage by stage,
    starting from c0, until c_max is reached (max. pm['max_concentration_stages'] stages,
    default MAX_CONCENTRATION_STAGES). Targets that need more stages are infeasible for NF.

    A cascade towards any target between c0 and c_max runs exactly the same stage
    simulations, it just stops earlier. Use evaluate_binary_nf_cascade() to get the
    results for such a target without re-simulating.
    '''
    sim = {'c0': c0, 'c_max': c_max, 'permeate': permeate, 'pm': pm, 'index': index,
           'stages': [], 'c_out': [], 'factors': []}

    if c0 == 0 or not check_concentration(c0, c_max, pm):
        return sim

    ns = 1
    stage_cut, A, T, nn, n_elements = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements']
    L_list, nu_list, solubility_list, D_list, P = [pm['L'][index]], [pm['nu'][index]], [pm['solubility'][index]], [pm['D'][index]], pm['P']
    h, l_module, l_mesh, df,theta,n_env,b_env = pm['h'], pm['l_module'], pm['l_mesh'], pm['df'], pm['theta'], pm['n_env'], pm['b_env']
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])
    constants = [L_list, nu_list, solubility_list, D_list, P, h, rho, l_module, eta, l_mesh, df,theta,n_env,b_env]

    # calculate approx. feed flow
    p0 = pm['p0'] # Pa
    pp = 0
    F0_ref = P*A*n_elements*(p0-pp) / stage_cut
    F0 = F0_ref
    c0_actual = c0

    max_stages = pm.get('max_concentration_stages', MAX_CONCENTRATION_STAGES)
    while check_concentration(c0_actual, c_max, pm) and len(sim['stages']) < max_stages:
        parameters = [F0, [c0_actual], A, T, nn, ns, p0, pp]
        try:
            mod_results = sd_stage_sim(n_elements,parameters, constants)
        except (RuntimeWarning, SimulationError):
            break  # targets reached by the previous stages remain valid

        if permeate:
            c0_actual, F_out = mod_results['cp'][0], mod_results['Fp']
        else:
            c0_actual, F_out = mod_results['cr'][0], mod_results['Fr']

        sim['stages'].append(mod_results)
        sim['c_out'].append(c0_actual)

        if check_concentration(c0_actual, c_max, pm):
            # stage outlet is split to parallel units to keep the stage feed flow ~F0_ref.
            # Permeate product: rounded up, so the next stage is fed with at least F0_ref (rounding
            # 0.75*F0_ref -> 1 unit would feed it with less than it permeates: no concentration)
            try:
                if permeate:
                    parallel_factor = math.ceil(F0_ref/F_out - 1e-9)
                else:
                    parallel_factor = round(F0_ref/F_out)
            except (OverflowError, ValueError, ZeroDivisionError):
                break
            sim['factors'].append(parallel_factor)
            F0 = parallel_factor*F_out

    return sim


def evaluate_binary_nf_cascade(sim, ctarget):
    '''
    Results of a binary NF cascade from sim['c0'] to ctarget (ctarget between c0 and c_max),
    using the stages simulated by simulate_binary_nf_cascade().
    Returns molar_energy_demand, recovery, total_area, n_stages, stages
    '''
    c0, pm = sim['c0'], sim['pm']
    stages = {}

    if c0 == 0:
        return float('inf'), 0, float('inf'), float('inf'), stages

    if (ctarget <= c0 and not pm['solvent_recovery']) or (ctarget >= c0 and pm['solvent_recovery']):
        return 0, 1, 0, 0, stages

    if check_concentration(sim['c_max'], ctarget, pm):
        raise ValueError('Target concentration is beyond the simulated cascade range.')

    if sim.get('model') == 'continuous':
        return _evaluate_continuous_nf_concentration(sim, ctarget)

    # first stage whose product reaches the target
    k = next((i for i, c in enumerate(sim['c_out']) if not check_concentration(c, ctarget, pm)), None)
    if k is None:
        # simulation failed or the stage limit was hit before reaching the target -> NF infeasible
        return float('inf'), 0, float('inf'), float('inf'), stages

    n_stages = k + 1
    parallel = sim['factors'][:k] + [1]  # last stage reaches the target -> no splitting

    for i in range(n_stages):
        stages[i] = dict(sim['stages'][i])
        stages[i]['no_in_parallel'] = np.prod(parallel[i:])

    A, n_elements, pump_eff, P, p0, pp = pm['A'], pm['n_elements'], pm['pump_eff'], pm['P'], pm['p0'], 0
    F0_ref = P*A*n_elements*(p0-pp) / pm['stage_cut']

    total_area = A * n_elements* sum(stages[i]['no_in_parallel'] for i in range(n_stages))

    if not sim['permeate']:
        power = (1/pump_eff) * np.prod(parallel) * p0 * F0_ref
        if not pm['solvent_recovery']:
            time = 1/(stages[n_stages-1]['Fr']*stages[n_stages-1]['cr'][0]) # for 1 mol
            molar_energy_demand = power*time
            recovery = (stages[n_stages-1]['Fr'] * stages[n_stages-1]['cr'][0]) / (F0_ref * c0 * np.prod(parallel))
        else:
            time = 1/(stages[n_stages-1]['Fr']) # for 1 m3
            molar_energy_demand = power*time
            recovery = (stages[n_stages-1]['Fr']) / (F0_ref * np.prod(parallel))
    else:
        power = (1/pump_eff) * sum(stages[i]['no_in_parallel'] * stages[i]['F0'] for i in range(n_stages)) * p0
        if not pm['solvent_recovery']:
            time = 1/(stages[n_stages-1]['Fp']*stages[n_stages-1]['cp'][0]) # for 1 mol
            molar_energy_demand = power*time
            recovery = (stages[n_stages-1]['Fp'] * stages[n_stages-1]['cp'][0]) / (F0_ref * c0 * np.prod(parallel))
        else:
            time = 1/(stages[n_stages-1]['Fp']) # for 1 m3
            molar_energy_demand = power*time
            recovery = (stages[n_stages-1]['Fp']) / (F0_ref * np.prod(parallel))

    return molar_energy_demand, recovery, total_area, n_stages, stages


def simulate_binary_nf_cascade_for(c0, c_max, pm, index=0):
    '''
    Retentate cascade for positive rejection, permeate cascade otherwise.
    pm['concentration_model'] (default 'branching'):
      'branching'  : stage-wise cascade with parallel units (simulate_binary_nf_cascade)
      'continuous' : tapered single-pass train simulated node by node
                     (simulate_continuous_nf_concentration); only for retentate products
                     (positive rejection, no solvent recovery), the branching cascade otherwise
    The result is evaluated with evaluate_binary_nf_cascade() in both cases.
    '''
    permeate = not pm['R'][index] > 0
    if pm.get('concentration_model', 'branching') == 'continuous' and not permeate and not pm['solvent_recovery']:
        return simulate_continuous_nf_concentration(c0, c_max, pm, index=index)
    return simulate_binary_nf_cascade(c0, c_max, pm, index=index, permeate=permeate)


# Continuous (tapered single-pass) concentration model: a node whose permeate flow is below this
# fraction of the pure-solvent permeate flow of the node is taken as the osmotic (flux) limit
CONTINUOUS_MIN_FLUX_FRACTION = 1e-3


def simulate_continuous_nf_concentration(c0, c_max, pm, index=0):
    '''
    Retentate concentration of one solute in a tapered single-pass membrane train, simulated
    node by node with the same node model as the branching cascade (node area A/nn, A: element area).

    Configuration (feed anchored): the feed is pressurized once and flows through elements in series.
    Every channel (element train) is fed with F0_ref = P*A*n_elements*p0/stage_cut, the same reference
    feed flow as a branching-cascade stage. Minimum-concentrate-flow rule: at every element boundary,
    if the next element (estimated with the permeate of the previous one) would bring the per-channel
    retentate flow below the stage outlet flow of the branching cascade, (1-stage_cut)*F0_ref, the
    channels are merged so that the per-channel flow returns to F0_ref (a new tapered section). The
    number of channels is a real number (results are per mol product; areas are reported for one
    outlet channel, as the branching cascade reports them for one last-stage unit).

    Limits (targets beyond them are infeasible for NF):
      - flow-path length: pm['max_concentration_stages']*n_elements*nn nodes (the path length of a
        branching cascade with the same stage limit),
      - flux limit: node permeate below CONTINUOUS_MIN_FLUX_FRACTION of the pure-solvent permeate
        (osmotic pressure reaches the applied pressure),
      - node simulation failure.
    Returns a sim dict for evaluate_binary_nf_cascade().
    '''
    sim = {'model': 'continuous', 'c0': c0, 'c_max': c_max, 'permeate': False, 'pm': pm, 'index': index,
           'c_out': [], 'F_out': [], 'area': [], 'channels': [], 'sections': [], 'F_feed': None,
           # bookkeeping for balance checks (same basis as F_out): cumulative permeate flow [m3/s] and
           # solute [mol/s], per-channel retentate flow [m3/s] after each node
           'Fp_cum': [], 'Np_cum': [], 'f_channel': []}

    if c0 == 0 or not check_concentration(c0, c_max, pm):
        return sim

    ns = 1
    stage_cut, A, T, nn, n_elements = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements']
    P, p0, pp = pm['P'], pm['p0'], 0
    L_arg = np.asarray([pm['L'][index]], dtype=float)
    nu_arg = np.asarray([pm['nu'][index]], dtype=float)
    D_list = [pm['D'][index]]
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])

    A_node = A / nn
    F0_ref = P*A*n_elements*(p0-pp) / stage_cut
    F_merge = (1-stage_cut)*F0_ref
    Fp_solvent_node = P*A_node*(p0-pp)
    max_nodes = pm.get('max_concentration_stages', MAX_CONCENTRATION_STAGES) * n_elements * nn

    F_total = F0_ref          # basis: one channel at the inlet
    f_ch = F0_ref             # flow per channel
    c = c0
    area = 0.0
    sections = 1
    sim['F_feed'] = F_total
    Fp_cum, Np_cum = 0.0, 0.0
    f_element_start = f_ch
    element_permeate = P*A*(p0-pp)  # per channel; first estimate: pure-solvent permeate of one element

    for node in range(max_nodes):
        if node > 0 and node % nn == 0:
            element_permeate = f_element_start - f_ch
            if f_ch - element_permeate < F_merge:
                f_ch = F0_ref     # merge channels at the element boundary (F_total unchanged)
                sections += 1
            f_element_start = f_ch
        n_ch = F_total / f_ch

        k_arg = np.asarray(spiral_wound_mass_transfer(f_ch, D_list, pm['h'], rho, eta, pm['l_mesh'],
                                                      pm['df'], pm['theta'], pm['n_env'], pm['b_env']), dtype=float)
        init = [f_ch - Fp_solvent_node, Fp_solvent_node, c, 1.1*c, 0.9*c]
        args = [f_ch, np.asarray([c], dtype=float), A_node, P, L_arg, p0, pp, nu_arg, k_arg, ns, T]
        try:
            sol = _solve_node(init, None, args)
        except (RuntimeWarning, SimulationError):
            break  # targets reached by the previous nodes remain valid

        Fr_ch, Fp_ch, cr, cp = sol[0], sol[1], sol[2], sol[2+2*ns]
        if not (Fr_ch > 0 and cr > 0) or Fp_ch < CONTINUOUS_MIN_FLUX_FRACTION*Fp_solvent_node:
            break  # flux limit: no further concentration possible

        Fp_cum += Fp_ch * n_ch
        Np_cum += Fp_ch * cp * n_ch
        area += n_ch * A_node
        F_total = Fr_ch * n_ch
        f_ch = Fr_ch
        c = cr

        sim['c_out'].append(c)
        sim['F_out'].append(F_total)
        sim['area'].append(area)
        sim['channels'].append(n_ch)
        sim['sections'].append(sections)
        sim['Fp_cum'].append(Fp_cum)
        sim['Np_cum'].append(Np_cum)
        sim['f_channel'].append(f_ch)

        if not check_concentration(c, c_max, pm):
            break

    return sim


def _evaluate_continuous_nf_concentration(sim, ctarget):
    '''evaluate_binary_nf_cascade() for simulate_continuous_nf_concentration() results.'''
    c0, pm = sim['c0'], sim['pm']
    j = next((i for i, c in enumerate(sim['c_out']) if not check_concentration(c, ctarget, pm)), None)
    if j is None:
        # path-length / flux limit or failure before reaching the target -> NF infeasible
        return float('inf'), 0, float('inf'), float('inf'), {}

    F_feed, F_out, c_out = sim['F_feed'], sim['F_out'][j], sim['c_out'][j]
    power = (1/pm['pump_eff']) * pm['p0'] * F_feed  # feed pressurized once
    molar_energy_demand = power / (F_out*c_out)
    recovery = (F_out*c_out) / (F_feed*c0)
    total_area = sim['area'][j] / sim['channels'][j]  # scaled to one outlet channel
    n_stages = sim['sections'][j]                       # number of tapered sections
    return molar_energy_demand, recovery, total_area, n_stages, {}


def binary_nf_flows(sim, ctarget):
    '''
    Flows of one binary NF concentration unit (as sized by the model) from sim['c0'] to ctarget,
    for both concentration models (branching cascade: one last-stage unit; continuous train: one
    outlet channel). Returns None if there is no NF step (ctarget not above c0, or no simulation)
    or it is infeasible, otherwise dict:
      F_in  [m3/s]  feed flow the unit takes
      N_in  [mol/s] solute fed
      N_out [mol/s] solute in the product
      area  [m2]    membrane area of the unit
    '''
    if sim is None:
        return None
    c0, pm = sim['c0'], sim['pm']
    if pm['solvent_recovery'] or c0 == 0 or not (ctarget > c0) or check_concentration(sim['c_max'], ctarget, pm):
        return None
    j = next((i for i, c in enumerate(sim['c_out']) if not check_concentration(c, ctarget, pm)), None)
    if j is None:
        return None

    if sim.get('model') == 'continuous':
        n_ch = sim['channels'][j]  # scaled to one outlet channel
        F_in = sim['F_feed'] / n_ch
        N_out = sim['F_out'][j] * sim['c_out'][j] / n_ch
        area = sim['area'][j] / n_ch
    else:
        parallel = sim['factors'][:j] + [1]
        F0_ref = pm['P']*pm['A']*pm['n_elements']*pm['p0'] / pm['stage_cut']
        last = sim['stages'][j]
        N_out = last['Fp']*last['cp'][0] if sim['permeate'] else last['Fr']*last['cr'][0]
        F_in = F0_ref * np.prod(parallel)  # every first-stage unit is fed with F0_ref
        area = pm['A'] * pm['n_elements'] * sum(np.prod(parallel[i:]) for i in range(j+1))
    return {'F_in': F_in, 'N_in': F_in*c0, 'N_out': N_out, 'area': area}


def targeted_binary_retentate_nf_cascade(c0,ctarget,pm,index=0):
    '''
    Considers only first solute of list
    Molar energy in J/mol
    '''
    sim = simulate_binary_nf_cascade(c0, ctarget, pm, index=index, permeate=False)
    return evaluate_binary_nf_cascade(sim, ctarget)

        
def targeted_binary_permeate_nf_cascade(c0,ctarget,pm,index=0):
    '''
    Only one solute
    '''
    sim = simulate_binary_nf_cascade(c0, ctarget, pm, index=index, permeate=True)
    return evaluate_binary_nf_cascade(sim, ctarget)
    

def targeted_solute_concentration_retentate_cascade(F0,c0,ctarget,pm,index=0):
    '''
    Considers only first solute of list
    '''

    assert not pm['solvent_recovery']

    ns = 1
    stage_cut, A, T, nn, n_elements, pump_eff = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements'], pm['pump_eff']
    L_list, nu_list, solubility_list, D_list, P = [pm['L'][index]], [pm['nu'][index]], [pm['solubility'][index]], [pm['D'][index]], pm['P']
    h, l_module, l_mesh, df,theta,n_env,b_env = pm['h'], pm['l_module'], pm['l_mesh'], pm['df'], pm['theta'], pm['n_env'], pm['b_env']
    Rej = pm['R'][index]
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])
    
    stages = {}

    if c0 == 0:
        return float('inf'), 0, float('inf'), float('inf'), stages

    if (ctarget <= c0 and not pm['solvent_recovery']) or (ctarget >= c0 and pm['solvent_recovery']):
        return 0, 1, 0, 0, stages

    p0 = pm['p0'] # Pa
    pp = 0
    
    F0_actual = F0
    c0_actual = c0

    n_stages = 0
    total_area = 0

    try:
        while check_concentration(c0_actual, ctarget, pm) and n_stages <= 19:
            # determine stage cut
            
            theta = min((1/Rej) * (1 - c0_actual/ctarget), 0.8)
            A_current = min(A, (F0_actual*theta)/(P*(p0-pp)))

            parameters = [F0_actual, [c0_actual], A_current, T, nn, ns, p0, pp]
            constants = [L_list, nu_list, solubility_list, D_list, P, h, rho, l_module * (A_current/A), eta, l_mesh, df,theta,n_env,b_env]

            mod_results = sd_stage_sim(n_elements,parameters, constants)
            stages[n_stages] = mod_results
            c0_actual = mod_results['cr'][0]
            F0_actual = mod_results['Fr']

            n_stages += 1
            total_area += A_current

            print(c0_actual, F0_actual, n_stages, total_area)

            if check_concentration(c0_actual, ctarget, pm) and (c0_actual*F0_actual)/(c0*F0) <= 0.01:
                "Too low recovery, return infeasibility"
                return float('inf'), 0, float('inf'), float('inf'), stages

    except (RuntimeWarning, SimulationError):
        return float('inf'), 0, float('inf'), float('inf'), stages
    
    if n_stages == 20 and check_concentration(c0_actual, ctarget, pm):
        return float('inf'), 0, float('inf'), float('inf'), stages
    
    power = (1/pump_eff) * p0 * F0
    time = 1/(stages[n_stages-1]['Fr']*stages[n_stages-1]['cr'][0]) # for 1 mol
    molar_energy_demand = power*time
    recovery = (stages[n_stages-1]['Fr'] * stages[n_stages-1]['cr'][0]) / (F0 * c0)

    return molar_energy_demand, recovery, total_area, n_stages, stages


def targeted_solute_concentration_permeate_cascade(F0,c0,ctarget,pm,index=0):
    '''
    Considers only first solute of list
    '''

    assert not pm['solvent_recovery']

    ns = 1
    stage_cut, A, T, nn, n_elements, pump_eff = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements'], pm['pump_eff']
    L_list, nu_list, solubility_list, D_list, P = [pm['L'][index]], [pm['nu'][index]], [pm['solubility'][index]], [pm['D'][index]], pm['P']
    h, l_module, l_mesh, df,theta,n_env,b_env = pm['h'], pm['l_module'], pm['l_mesh'], pm['df'], pm['theta'], pm['n_env'], pm['b_env']
    Rej = pm['R'][index]
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])
    stages = {}

    if c0 == 0:
        return float('inf'), 0, float('inf'), float('inf'), stages

    if (ctarget <= c0 and not pm['solvent_recovery']) or (ctarget >= c0 and pm['solvent_recovery']):
        return 0, 1, 0, 0, stages

    p0 = pm['p0'] # Pa
    pp = 0
    
    F0_actual = F0
    c0_actual = c0

    n_stages = 0
    total_area = 0

    try:
        while check_concentration(c0_actual, ctarget, pm) and n_stages <= 19:
            # determine stage cut
            
            theta = max((1/Rej) * (1 - (1-Rej)*(c0_actual/ctarget)), 0.2)
            A_current = min(A, (F0_actual*theta)/(P*(p0-pp)))

            parameters = [F0_actual, [c0_actual], A_current, T, nn, ns, p0, pp]
            constants = [L_list, nu_list, solubility_list, D_list, P, h, rho, l_module * (A_current/A), eta, l_mesh, df,theta,n_env,b_env]

            mod_results = sd_stage_sim(n_elements,parameters, constants)
            stages[n_stages] = mod_results
            c0_actual = mod_results['cp'][0]
            F0_actual = mod_results['Fp']

            n_stages += 1
            total_area += A_current

            if check_concentration(c0_actual, ctarget, pm) and (c0_actual*F0_actual)/(c0*F0) <= 0.01:
                "Too low recovery, return infeasibility"
                return float('inf'), 0, float('inf'), float('inf'), stages

    except (RuntimeWarning, SimulationError):
        return float('inf'), 0, float('inf'), float('inf'), stages
    
    if n_stages == 20 and check_concentration(c0_actual, ctarget, pm):
        return float('inf'), 0, float('inf'), float('inf'), stages
    
    power = (1/pump_eff) * sum(stages[i]['F0'] for i in range(n_stages)) * p0
    time = 1/(stages[n_stages-1]['Fp']*stages[n_stages-1]['cp'][0]) # for 1 mol
    molar_energy_demand = power*time
    recovery = (stages[n_stages-1]['Fp'] * stages[n_stages-1]['cp'][0]) / (F0 * c0)

    return molar_energy_demand, recovery, total_area, n_stages, stages


### TERNARY

def targeted_ternary_retentate_nf_cascade(cfeed,cratio_target,pm):
    '''
    Separation of two solutes.
    Model algorithm keeps input flow rate of each stage constant.
    '''
    # Assign parameters

    ns = 2
    stage_cut, A, T, nn, n_elements, pump_eff = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements'], pm['pump_eff']
    L_list, nu_list, solubility_list, D_list, P = pm['L'], pm['nu'], pm['solubility'], pm['D'], pm['P']
    h, l_module, l_mesh, df,theta,n_env,b_env = pm['h'], pm['l_module'], pm['l_mesh'], pm['df'], pm['theta'], pm['n_env'], pm['b_env']
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])
    constants = [L_list, nu_list, solubility_list, D_list, P, h, rho, l_module, eta, l_mesh, df,theta,n_env,b_env]

    # Determine which solute will be enriched
    stages = {}
    if L_list[0] < L_list[1]:
        def c_ratio(c):
            return c[0]/c[1]
    elif L_list[0] > L_list[1]:
        def c_ratio(c):
            return c[1]/c[0]
        
    # Catch if separation is impossible
    if L_list[0] == L_list[1] or pm['R'][0] == pm['R'][1]:
        return float('inf'), 0, float('inf'), float('inf'), 0, stages

    # Catch if separation is unnecessary
    if cratio_target < c_ratio(cfeed):
        if L_list[0] < L_list[1]:
            c_final = cfeed[0]
        elif L_list[0] > L_list[1]:
            c_final = cfeed[1]
        return 0, 1, 0, 0, c_final, stages

    # Calculate stage feed flow based on approximate stage cut
    p0 = pm['p0']
    pp = 0
    
    F0_ref = P*A*n_elements*(p0-pp) / stage_cut
    F0 = F0_ref

    c0 = cfeed.copy()
    c0_actual = c0.copy()

    # simulating process
    n_stages = 0
    # warnings.simplefilter('error', RuntimeWarning)

    conc_lost = False

    # print('STARTING TERNARY NANOFILTRATION SIMULATION',solubility_list)

    try:
        while c_ratio(c0_actual) < cratio_target and n_stages <= 19:
            # print()
            # print('sim params: ',F0,c0_actual)
            parameters = [F0, c0_actual, A, T, nn, ns, p0, pp]  
            mod_results = sd_stage_sim(n_elements,parameters, constants)

            #Check if we have surpassed solubility limits
            solution_factors = [mod_results['cr'][0]/solubility_list[0], mod_results['cr'][1]/solubility_list[1]]

            if (solution_factors[0] >= 0.95 or solution_factors[1] >= 0.95) and n_stages == 0:
                c0[0] = c0[0] * 0.5
                c0[1] = c0[1] * 0.5
                c0_actual = c0.copy()
            else:
                stages[n_stages] = mod_results
                if c_ratio(mod_results['cr']) < cratio_target:
                    c0_actual[0] = (mod_results['cr'][0] * mod_results['Fr'])/F0
                    c0_actual[1] = (mod_results['cr'][1] * mod_results['Fr'])/F0
                    mod_results['Fd'] = mod_results['Fp'] # dilution rate corresponds to the lost permeate
                else:
                    c0_actual[0] = mod_results['cr'][0]
                    c0_actual[1] = mod_results['cr'][1]
                    mod_results['Fd'] = 0
                # print('stage success','Fr',Fr_actual,'c_ratio',c_ratio(c0_actual),'parallels',parallel,'c',c0_actual)
                n_stages += 1
            
            if c0_actual[0] < c0[0] * 0.001 or c0_actual[1] < c0[1] * 0.001:
                conc_lost = True
                break

    except (RuntimeWarning, SimulationError):
        return float('inf'), 0, float('inf'), float('inf'), 0, stages
    
    if (n_stages == 20 and c_ratio(c0_actual) < cratio_target) or conc_lost:
        return float('inf'), 0, float('inf'), float('inf'), 0, stages
    
    # Calculating total area, power
    total_area = A * n_elements * n_stages
    dilution_power = (1/pump_eff) * sum(stages[i]['Fd'] for i in range(n_stages)) * p0
    power = (1/pump_eff) * p0 * F0 + dilution_power

    # Calculating recovery, necessary time, final concentration
    if L_list[0] < L_list[1]:
        recovery = (stages[n_stages-1]['Fr'] * stages[n_stages-1]['cr'][0]) / (F0_ref * c0[0])
        time = 1/(stages[n_stages-1]['Fr']*stages[n_stages-1]['cr'][0])
        c_final = stages[n_stages-1]['cr'][0]
    else:
        recovery = (stages[n_stages-1]['Fr'] * stages[n_stages-1]['cr'][1]) / (F0_ref * c0[1])
        time = 1/(stages[n_stages-1]['Fr']*stages[n_stages-1]['cr'][1])
        c_final = stages[n_stages-1]['cr'][1]
    
    molar_energy_demand = power*time

    # print()
    # print('No. of stages:',n_stages,'Recovery:',recovery,'E Demand:',molar_energy_demand)

    return molar_energy_demand, recovery, total_area, n_stages, c_final, stages


def targeted_ternary_permeate_nf_cascade(cfeed, cratio_target, pm):
    '''
    Two solutes
    '''

    ns = 2
    stage_cut, A, T, nn, n_elements, pump_eff = pm['stage_cut'], pm['A'], pm['T'], pm['nn'], pm['n_elements'], pm['pump_eff']
    L_list, nu_list, solubility_list, D_list, P = pm['L'], pm['nu'], pm['solubility'], pm['D'], pm['P']
    h, l_module, l_mesh, df,theta,n_env,b_env = pm['h'], pm['l_module'], pm['l_mesh'], pm['df'], pm['theta'], pm['n_env'], pm['b_env']
    rho = solvent_property('density',pm['solvent'])
    eta = solvent_property('viscosity',pm['solvent'])
    constants = [L_list, nu_list, solubility_list, D_list, P, h, rho, l_module, eta, l_mesh, df,theta,n_env,b_env]

    stages = {}
    if L_list[0] < L_list[1]:
        def c_ratio(c):
            return c[1]/c[0]
    elif L_list[0] > L_list[1]:
        def c_ratio(c):
            return c[0]/c[1]
    
    if L_list[0] == L_list[1] or pm['R'][0] == pm['R'][1]:
        return float('inf'), 0, float('inf'), float('inf'), 0, stages

    if cratio_target < c_ratio(cfeed):
        if L_list[0] < L_list[1]:
            c_final = cfeed[1]
        elif L_list[0] > L_list[1]:
            c_final = cfeed[0]
        return 0, 1, 0, 0, c_final, stages

    # calculate approx. feed flow / pressure
    p0 = pm['p0']
    pp = 0
    
    F0_ref = P*A*n_elements*(p0-pp) / stage_cut
    F0 = F0_ref

    c0 = cfeed.copy()
    c0_actual = c0.copy()

    n_stages = 0
    conc_lost = False
    # warnings.simplefilter('error', RuntimeWarning)
    # try:
    while c_ratio(c0_actual) < cratio_target and n_stages <= 19:
        parameters = [F0, c0_actual, A, T, nn, ns, p0, pp]
        try:
            mod_results = sd_stage_sim(n_elements,parameters, constants)
        except SimulationError:
            return float('inf'), 0, float('inf'), float('inf'), 0, stages

        solution_factors = [mod_results['cp'][0]/solubility_list[0], mod_results['cp'][1]/solubility_list[1]]

        if (solution_factors[0] >= 0.95 or solution_factors[1] >= 0.95) and n_stages == 0:
            c0[0] = c0[0] * 0.5
            c0[1] = c0[1] * 0.5
            c0_actual = c0.copy()
        else:
            stages[n_stages] = mod_results
            if c_ratio(mod_results['cp']) < cratio_target:
                c0_actual[0] = (mod_results['cp'][0] * mod_results['Fp'])/F0
                c0_actual[1] = (mod_results['cp'][1] * mod_results['Fp'])/F0
                mod_results['Fd'] = mod_results['Fr'] # dilution rate corresponds to the lost retentate
            else:
                c0_actual[0] = mod_results['cp'][0]
                c0_actual[1] = mod_results['cp'][1]
                mod_results['Fd'] = 0
            # print('stage success','Fr',Fr_actual,'c_ratio',c_ratio(c0_actual),'parallels',parallel,'c',c0_actual)
            n_stages += 1
            # print(c_ratio(c0_actual))
        
        # if c0_actual[0] < c0[0] * 0.001 or c0_actual[1] < c0[1] * 0.001:
        #     conc_lost = True
        #     break

    # except RuntimeWarning:
    #     return float('inf'), 0, float('inf'), float('inf'), 0, stages
    
    if (n_stages == 20 and c_ratio(c0_actual) < cratio_target) or conc_lost:
        return float('inf'), 0, float('inf'), float('inf'), 0, stages
    
    # every stage feed F0 (permeate of the previous stage + diluent) is pressurized from the
    # permeate side, so the diluent is already included in n_stages*F0 (no separate dilution power)
    power = (1/pump_eff) * n_stages * F0 * p0
    total_area = A * n_elements * n_stages

    if L_list[0] < L_list[1]:
        recovery = (stages[n_stages-1]['Fp'] * stages[n_stages-1]['cp'][1]) / (F0_ref * c0[1])
        time = 1/(stages[n_stages-1]['Fp']*stages[n_stages-1]['cp'][1])
        c_final = stages[n_stages-1]['cp'][1]
    else:
        recovery = (stages[n_stages-1]['Fp'] * stages[n_stages-1]['cp'][0]) / (F0_ref * c0[0])
        time = 1/(stages[n_stages-1]['Fp']*stages[n_stages-1]['cp'][0])
        c_final = stages[n_stages-1]['cp'][0]
    molar_energy_demand = power*time

    # print(molar_energy_demand, recovery, total_area, n_stages, c_final, stages)
    return molar_energy_demand, recovery, total_area, n_stages, c_final, stages


##### EVAPORATION ENERGY CALCULATION ###################################################################################


def evaporation_energy(c0,ctarget,pm,solvent=None):
    '''
    Only considers first solute
    c: mol/m3
    solvent: solvent that is evaporated (default pm['solvent']; e.g. the extractor for a product
    that ends up in the extractor phase)
    '''
    solvent = pm['solvent'] if solvent is None else solvent
    if (ctarget <= c0 and not pm['solvent_recovery']) or (ctarget >= c0 and pm['solvent_recovery']):
        return 0
    
    if c0 == 0 and pm['solvent_recovery'] == False:
        return float('inf')
    elif c0 == 0 and pm['solvent_recovery']:
        return 0
    
    rho = solvent_property('density',solvent)
    M = solvent_property('molar_mass',solvent)
    dH = solvent_property('heat_of_evaporation',solvent)

    try:
        if pm['solvent_recovery'] == False:
            molar_energy_demand = (1-pm['heat_integration_eff'])*(1/pm['evap_eff'])*(rho/(M))*((1/(c0))-(1/(ctarget)))*(dH)
        elif pm['solvent_recovery']:
            molar_energy_demand = (1-pm['heat_integration_eff'])*(1/pm['evap_eff'])*(rho/(M))*(dH)
        return molar_energy_demand
    except RuntimeWarning:
        return float('inf')


##### COUPLED ENERGY CALCULATION ###########################################################################################


def concentration_grid(c_start, c_end, c_resolution, pm):
    '''
    Candidate NF -> evaporation shift concentrations of the coupled processes.
    pm['concentration_grid']: 'linear' (default, legacy) or 'log' (log-spaced: also covers moderate
    NF concentration factors when c_end >> c_start).
    '''
    grid = pm.get('concentration_grid', 'linear')
    if grid == 'log' and c_start > 0 and c_end > 0:
        # clipped: for (nearly) equal ends, rounding can put points beyond c_end (the simulated range)
        return np.clip(np.geomspace(c_start, c_end, c_resolution), min(c_start, c_end), max(c_start, c_end))
    if grid not in ('linear', 'log'):
        raise ValueError(f"Unknown concentration grid: {grid}")
    return np.linspace(c_start, c_end, c_resolution)



def coupled_binary_energy(c0,ctarget,pm,c_resolution=10,index=0,cascade_sim=None):
    '''
    Calculates optimal configuration of continuous NF and evaporation in series. The number of NF stages is calculated from the overall c0 and ct.
    Index argument is useful in ternary parameter situations
    cascade_sim: optional result of simulate_binary_nf_cascade_for(c0,ctarget,pm,index) to reuse.
    The NF cascade is simulated once up to ctarget and evaluated at every intermediate
    concentration (identical results to separate cascades).
    '''

    if c0 == 0:
        return float('inf'), 0, float('inf'), 0, float('inf'), float('inf'), float('inf')

    if ctarget <= c0:
        return 0, 1, 0, 0, 0, 0, 0

    conc = concentration_grid(c0,ctarget,c_resolution,pm)
    c_shift = c0
    E_list = []

    optimal_E = evaporation_energy(c0,ctarget,pm)
    c_shift = c0

    optimal_E_cnf = 0
    optimal_E_eva = optimal_E
    optimal_area = 0
    optimal_n_stages = 0

    optimal_recovery = 1

    opt_config = 'cnf+evap'

    if cascade_sim is None:
        cascade_sim = simulate_binary_nf_cascade_for(c0, ctarget, pm, index=index)

    for c in conc:
        # retentate cascade if pm['R'][index] > 0, permeate cascade otherwise
        nf_molar_energy, nf_recovery, total_area, n_stages, elements = evaluate_binary_nf_cascade(cascade_sim, c)
        evap_molar_energy = evaporation_energy(c,ctarget,pm)
        total_energy = nf_molar_energy + evap_molar_energy

        E_list.append(total_energy)

        if total_energy < optimal_E:
            optimal_E = total_energy
            c_shift = c
            optimal_E_cnf = nf_molar_energy
            optimal_E_eva = evap_molar_energy
            optimal_recovery = nf_recovery
            optimal_area = total_area
            optimal_n_stages = n_stages

    return optimal_E, optimal_recovery, optimal_area, c_shift, optimal_E_cnf, optimal_E_eva, optimal_n_stages


def coupled_binary_energy_after_ternary(E_ternary,c1,c_target,solute_idx,pm,c_resolution=10,cascade_sim=None):
    '''
    Calculates optimal configuration of continuous NF and evaporation in series. The number of NF stages is calculated from the overall c0 and ct.
    solute_idx: solute to examine from parameters in pm
    cascade_sim: optional result of simulate_binary_nf_cascade_for(c1,c_target,pm,solute_idx) to reuse.
    '''

    if c1 == 0:
        return float('inf'), float('inf'), float('inf'), float('inf'), 0, float('inf'), float('inf'), 0

    if c_target <= c1:
        return 0, E_ternary, 0, 0, 1, 0, 0, 0

    conc = concentration_grid(c1,c_target,c_resolution,pm)
    c_shift = c1
    E_list = []
    recovery = 1
    n_stages = 0
    area = 0

    # Initialization
    if c_target < c1 or pm['R'][solute_idx] == 0:
        pass
    else:
        E_eva_min = evaporation_energy(c1,c_target,pm)
        E_nf_min = 0
        recovery = 1
        c_shift = c1
        n_stages = 0
        area = 0

    if c_target < c1:
        E_nf_min = 0
        E_eva_min = 0
        recovery = 1
        c_shift = c1
        n_stages = 0
        area = 0
    elif pm['R'][solute_idx] == 0:
        E_nf_min = 0
        E_eva_min = evaporation_energy(c1,c_target,pm)
        recovery = 1
        c_shift = c1
        n_stages = 0
        area = 0
    else:
        E_min = E_ternary/recovery + E_eva_min
        if cascade_sim is None:
            cascade_sim = simulate_binary_nf_cascade_for(c1, c_target, pm, index=solute_idx)
        for c in conc:
            # retentate cascade if pm['R'][solute_idx] > 0, permeate cascade otherwise
            E_nf, recovery_nf, total_area_nf, n_stages_nf, _ = evaluate_binary_nf_cascade(cascade_sim, c)
            E_eva = evaporation_energy(c,c_target,pm)
            if recovery_nf == 0:
                E = float('inf')
            else:
                E = E_ternary/recovery_nf + E_nf + E_eva
            E_list.append(E) 
            if E < E_min:
                E_nf_min = E_nf
                E_eva_min = E_eva
                recovery = recovery_nf
                c_shift = c
                E_min = E
                n_stages = n_stages_nf
                area = total_area_nf
    
    E_binary_min = E_nf_min + E_eva_min
    corrected_ternary_E = E_ternary/recovery
    nanofiltration_E = E_nf_min
    evaporation_E = E_eva_min

    return E_binary_min, corrected_ternary_E, nanofiltration_E, evaporation_E, recovery, n_stages, area, c_shift


#### EXTRACTION CALCULATIONS ####################################################################################

# Upper limit of counter-current extraction stages. When the two partition coefficients are almost
# equal the stage loops would otherwise run (practically) forever; beyond the limit the extraction
# is treated as infeasible.
# Practical limit of equilibrium stages per extraction branch, the same for multi-stage batch
# (cross-current, fresh extractor in every stage) and counter-current extraction. Branches that need more
# stages are infeasible (extraction routes -> inf energy / solvent consumption).
MAX_EXTRACTION_STAGES = 20


class ExtractionInfeasible(Exception):
    '''Raised when the extraction target cannot be reached within MAX_EXTRACTION_STAGES.'''
    pass


def _check_extraction_stages(*stages):
    '''Raises ExtractionInfeasible if a (needed) branch exceeds MAX_EXTRACTION_STAGES (inf/nan stages included).'''
    for s in stages:
        if not (s <= MAX_EXTRACTION_STAGES):
            raise ExtractionInfeasible('extraction stage limit exceeded')


def _extracted_fraction(K):
    '''K/(1+K), the fraction of a solute in the extractor phase after one equilibrium step (flow ratio 1),
    evaluated without overflow for very large K.'''
    K = np.float64(K)
    if np.isinf(K):
        return np.float64(1.0)
    return K/(1+K)


def extraction(case,c0,c_ratio_t,KA,KB,just_impurity=False):
    '''
    Multi-stage (cross-current) batch extraction, flow ratio 1 (fresh extractor of the feed volume per stage).
    K is defined as:
    K = c(extractor)/c(original)

    A-standard: A prefers original solution better
    B-standard: B prefers original solution better

    Branch 1 (n stages): product in the original phase; branch 2 (m stages): product in the extractor phase.
    The branches needed for the products (both for solute separation; for impurity removal (just_impurity)
    only the branch of the main solute A) must not exceed MAX_EXTRACTION_STAGES (ExtractionInfeasible).
    '''
    cA_0 = c0[0]
    cB_0 = c0[1]
    c_ratio_0 = cA_0 / cB_0

    # Determine target ratios
    if case == 'A-standard':
        c_ratio_t_1 = c_ratio_t
        c_ratio_t_2 = 1/c_ratio_t
    elif case == 'B-standard':
        c_ratio_t_1 = 1/c_ratio_t
        c_ratio_t_2 = c_ratio_t   

    extraction_constant = (1+KB)/(1+KA)
    n = np.ceil(np.log(c_ratio_t_1/c_ratio_0)/np.log(extraction_constant))
    try:
        cA_1_final = cA_0/np.power((1+KA),n)
        cB_1_final = cB_0/np.power((1+KB),n)
    except:
        cA_1_final = 0
        cB_1_final = 0

    m = np.ceil(np.log(c_ratio_t_2/c_ratio_0)/np.log((KA/KB)*extraction_constant))
    if not just_impurity:
        _check_extraction_stages(n, m)
    elif case == 'A-standard':
        _check_extraction_stages(n)
    else:
        _check_extraction_stages(m)
    try:
        # K^m/(1+K)^m written as (K/(1+K))^m: the separate powers overflow for large K and m
        # (inf/inf -> nan, or inf/finite -> recovery = inf) although the ratio is <= 1
        cA_2_final = np.power(_extracted_fraction(KA),m)*cA_0
        cB_2_final = np.power(_extracted_fraction(KB),m)*cB_0
    except:
        cA_2_final = 0
        cB_2_final = 0

    if case == 'A-standard':
        if cB_1_final != 0:
            c_ratio_1_final = cA_1_final/cB_1_final
        elif cA_1_final !=0 and cB_1_final ==0:
            c_ratio_1_final = c_ratio_t
        else:
            c_ratio_1_final = 0
        if cA_2_final != 0:
            c_ratio_2_final = cB_2_final/cA_2_final
        elif cB_2_final !=0 and cA_2_final ==0:
            c_ratio_2_final = c_ratio_t
        else:
            c_ratio_2_final = 0
        recovery_A = cA_1_final/cA_0
        recovery_B = cB_2_final/cA_0

    elif case == 'B-standard':
        if cA_1_final != 0:
            c_ratio_1_final = cB_1_final/cA_1_final
        elif cB_1_final != 0 and cA_1_final ==0:
            c_ratio_1_final = c_ratio_t
        else:
            c_ratio_1_final = 0
        if cB_2_final != 0:
            c_ratio_2_final = cA_2_final/cB_2_final
        elif cA_2_final != 0 and cB_2_final ==0:
            c_ratio_2_final = c_ratio_t
        else:
            c_ratio_2_final = 0
        recovery_A = cA_2_final/cA_0
        recovery_B = cB_1_final/cA_0

    return cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m


def counter_current_extraction(case,c0,c_ratio_t,KA,KB,just_impurity=False):
    '''
    Continuous counter current extraction based on Perry's handbook
    Looks like it doesnt work when both solutes prefer the original solvent -> there is an inherent limit
    Therefore if both solutes prefer the same solvent it will ruin one of the extraction branches
    1. n stages of counter current extraction
    2. m stages where the final extractor solution stream is the feed and original solvent the extractor

    If extraction is for purity removal only then solute on index 0 (solute A) is considered the main / target solute
    Ratio of flow rates is 1.
    '''

    cA_0 = c0[0]
    cB_0 = c0[1]

    cA_n = cA_0
    cB_n = cB_0
    cA_m = cA_0
    cB_m = cB_0
    n = 0
    m = 0
    c_ratio_n = cA_0/cB_0
    c_ratio_m = cB_0/cA_0
    rec_A = 1
    rec_B = 1

    if just_impurity and case=='A-standard':
        while cA_n/cB_n < c_ratio_t:
            n += 1
            if n > MAX_EXTRACTION_STAGES:
                raise ExtractionInfeasible('extraction stage limit exceeded')
            cA_n = cA_0*(KA-1)/(np.power(KA,(n+1))-1)
            cB_n = cB_0*(KB-1)/(np.power(KB,(n+1))-1)
        c_ratio_n = cA_n/cB_n
        rec_A = cA_n/cA_0
    elif just_impurity and case=='B-standard':
        cA_ext = _extracted_fraction(KA)*cA_0  # conc. of A in the extracting solvent after 1 step
        cB_ext = _extracted_fraction(KB)*cB_0
        cA_m = cA_ext
        cB_m = cB_ext
        while cA_m/cB_m < c_ratio_t:
            m += 1
            if m + 1 > MAX_EXTRACTION_STAGES:  # + the initial extraction contact
                raise ExtractionInfeasible('extraction stage limit exceeded')
            cA_m = cA_ext*(1/KA-1)/(np.power(1/KA,(m+1))-1)
            cB_m = cB_ext*(1/KB-1)/(np.power(1/KB,(m+1))-1)
        c_ratio_m = cA_m/cB_m
        rec_A = cA_m/cA_0
        m += 1  # reported stages include the initial extraction contact (m is not used further)

    if just_impurity == False and case == 'A-standard':
        while cA_n/cB_n < c_ratio_t:
            n += 1
            if n > MAX_EXTRACTION_STAGES:
                raise ExtractionInfeasible('extraction stage limit exceeded')
            cA_n = cA_0*(KA-1)/(np.power(KA,(n+1))-1)
            cB_n = cB_0*(KB-1)/(np.power(KB,(n+1))-1)
            if cB_n == 0 and cA_n != 0:
                c_ratio_n = float('inf')
                break
            elif cB_n == 0 and cA_n == 0:
                c_ratio_n = 0
            else:
                c_ratio_n = cA_n/cB_n

        cA_ext = cA_0 - cA_n
        cB_ext = cB_0 - cB_n

        cA_m = cA_ext
        cB_m = cB_ext

        if cA_m != 0:
            while cB_m/cA_m < c_ratio_t:
                m += 1
                if m > MAX_EXTRACTION_STAGES:
                    raise ExtractionInfeasible('extraction stage limit exceeded')
                cA_m = cA_ext*(1/KA-1)/(np.power(1/KA,(m+1))-1)
                cB_m = cB_ext*(1/KB-1)/(np.power(1/KB,(m+1))-1)
                if cA_m == 0 and cB_m != 0:
                    c_ratio_m = float('inf')
                    break
                elif cA_m == 0 and cB_m == 0:
                    c_ratio_m = 0
                else:
                    c_ratio_m = cB_m/cA_m
        else:
            c_ratio_m = float('inf')

        rec_A = cA_n/cA_0
        rec_B = cB_m/cB_0

    elif just_impurity == False and case == 'B-standard':
        while cB_n/cA_n < c_ratio_t:
            n += 1
            if n > MAX_EXTRACTION_STAGES:
                raise ExtractionInfeasible('extraction stage limit exceeded')
            cA_n = cA_0*(KA-1)/(np.power(KA,(n+1))-1)
            cB_n = cB_0*(KB-1)/(np.power(KB,(n+1))-1)
            if cA_n == 0 and cB_n != 0:
                c_ratio_n = float('inf')
                break
            elif cB_n == 0 and cA_n == 0:
                c_ratio_n = 0
            else:
                c_ratio_n = cB_n/cA_n

        cA_ext = cA_0 - cA_n
        cB_ext = cB_0 - cB_n

        cA_m = cA_ext
        cB_m = cB_ext
        
        if cB_m != 0:
            while cA_m/cB_m < c_ratio_t:
                m += 1
                if m > MAX_EXTRACTION_STAGES:
                    raise ExtractionInfeasible('extraction stage limit exceeded')
                cA_m = cA_ext*(1/KA-1)/(np.power(1/KA,(m+1))-1)
                cB_m = cB_ext*(1/KB-1)/(np.power(1/KB,(m+1))-1)
                if cB_m == 0 and cA_m != 0:
                    c_ratio_m = float('inf')
                    break
                elif cB_m == 0 and cA_m == 0:
                    c_ratio_m = 0
                else:
                    c_ratio_m = cA_m/cB_m
        else:
            c_ratio_m = float('inf')

        rec_A = cA_m/cA_0
        rec_B = cB_n/cB_0

    c_ratio_1_final = c_ratio_n
    c_ratio_2_final = c_ratio_m
    cA_1_final = cA_n
    cB_1_final = cB_n
    cA_2_final = cA_m
    cB_2_final = cB_m
    recovery_A = rec_A
    recovery_B = rec_B

    return cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m


def extraction_wrapper(c0,c_ratio_t,A_logPhi,B_logPhi,just_impurity=False):
    '''
    Wrapper function that chooses the appropriate extraction process (multi-stage batch or continuous counter-current)
    For impurities main solute is in index 0

    K = c(extractor)/c(original)
    '''

    # Choose case
    if A_logPhi == B_logPhi:
        return 'Null-standard', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, float('inf'), float('inf')

    if A_logPhi < B_logPhi:
        case = 'A-standard'
    elif B_logPhi < A_logPhi:
        case = 'B-standard'
    else:
        return 'Null-standard', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, float('inf'), float('inf')
    
    KA = np.power(10,A_logPhi)
    KB = np.power(10,B_logPhi)

    try:
        if A_logPhi * B_logPhi < 0:
            cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m = counter_current_extraction(case,c0,c_ratio_t,KA,KB,just_impurity=just_impurity)
            process = 'counter-current'
        elif just_impurity and A_logPhi*B_logPhi > 0 and KA > 1 and case == 'A-standard':
            cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m = counter_current_extraction(case,c0,c_ratio_t,KA,KB,just_impurity=just_impurity)
            process = 'counter-current'
        elif just_impurity and A_logPhi*B_logPhi > 0 and KB < 1 and case == 'B-standard':
            cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m = counter_current_extraction(case,c0,c_ratio_t,KA,KB,just_impurity=just_impurity)
            process = 'counter-current'
        else:
            cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m = extraction(case,c0,c_ratio_t,KA,KB,just_impurity=just_impurity)
            process = 'batch'
    except (RuntimeWarning, ExtractionInfeasible, ZeroDivisionError, OverflowError):
        inf = float('inf')
        cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m = 0, 0, 1, 0, 0, 1, 0, 0, inf, inf
        process = 'failed'

    if math.isnan(cA_1_final):
        cA_1_final = 0
    if math.isnan(cB_1_final):
        cB_1_final = 0
    if math.isnan(c_ratio_1_final):
        c_ratio_1_final = 1
    if math.isnan(cA_2_final):
        cA_2_final = 0
    if math.isnan(cB_2_final):
        cB_2_final = 0
    if math.isnan(c_ratio_2_final):
        c_ratio_2_final = 1
    if math.isnan(recovery_A):
        recovery_A = 0
    if math.isnan(recovery_B):
        recovery_B = 0

    def _consumption(stages, c):
        # zero (or invalid) final concentration -> infinite solvent consumption
        if c == 0 or _is_nan(c) or _is_nan(stages):
            return float('inf')
        return stages / c

    if process == 'failed':
        solvent_consumption_A = float('inf')
        solvent_consumption_B = float('inf')
    elif case == 'A-standard':
        if process == 'batch':
            solvent_consumption_A = _consumption(n, cA_1_final)
            solvent_consumption_B = _consumption(m, cB_2_final)
        if process == 'counter-current':
            solvent_consumption_A = _consumption(1, cA_1_final)
            solvent_consumption_B = _consumption(2, cB_2_final)
    elif case == 'B-standard':
        if process == 'batch':
            solvent_consumption_A = _consumption(m, cA_2_final)
            solvent_consumption_B = _consumption(n, cB_1_final)
        if process == 'counter-current':
            solvent_consumption_A = _consumption(2, cA_2_final)
            solvent_consumption_B = _consumption(1, cB_1_final)

    return case, cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, recovery_A, recovery_B, n, m, solvent_consumption_A, solvent_consumption_B


### PRODUCTION RATE AND MEMBRANE AREA ACCOUNTING ##################################################################

# Operation of a ternary NF train followed by a binary NF concentration unit (pm['operation_mode']):
#   'semi-batch' : the ternary train runs non-stop; its product is collected and processed by the
#                  binary unit (as sized by the concentration model) intermittently. Whole binary
#                  units: n_b = ceil(ternary outflow / binary unit feed), utilization < 1.
#   'continuous' : the binary unit is scaled to the ternary outflow (equivalently: as many ternary
#                  trains as one binary unit needs), utilization = 1.
# Both give the same production rate (set by the ternary train); only the binary area differs.
OPERATION_MODES = ('semi-batch', 'continuous')
DEFAULT_OPERATION_MODE = 'semi-batch'


def ternary_nf_train(n_stages, stages, c_final, area, permeate):
    '''
    Product stream of one ternary NF train: dict(F_out [m3/s], N_out [mol/s], area [m2]),
    None if no ternary NF stage is needed (or the cascade is infeasible).
    '''
    if not n_stages or not np.isfinite(n_stages) or not stages or not (c_final > 0):
        return None
    last = stages[n_stages-1]
    F_out = last['Fp'] if permeate else last['Fr']
    return {'F_out': F_out, 'N_out': F_out*c_final, 'area': area}


def _infeasible_production():
    return {'rate': 0.0, 'area': float('inf'), 'specific_area': float('inf'), 'binary_utilization': float('nan')}


def route_production(feasible, ternary=None, binary=None, operation_mode=DEFAULT_OPERATION_MODE):
    '''
    Production rate and membrane area of one process route (one solute).
      ternary: ternary_nf_train() result, None if there is no sized ternary NF step
               (extraction, or no ternary separation needed)
      binary:  binary_nf_flows() result, None if there is no binary NF concentration step
    Returns dict:
      rate               [mol/h]   product rate (nan if no membrane step sizes the process)
      area               [m2]      membrane area for this rate (operation mode dependent)
      specific_area      [m2 h/mol] area / rate: membrane cost per mol = cost*specific_area/lifetime
      binary_utilization [-]       time fraction the binary NF unit operates (nan: no binary NF step)
    '''
    if operation_mode not in OPERATION_MODES:
        raise ValueError(f'Unknown operation mode: {operation_mode}')
    if not feasible:
        return _infeasible_production()

    utilization = float('nan')
    if ternary is None and binary is None:
        return {'rate': float('nan'), 'area': 0.0, 'specific_area': 0.0, 'binary_utilization': utilization}
    if ternary is None:
        N, area, utilization = binary['N_out'], binary['area'], 1.0
    elif binary is None:
        N, area = ternary['N_out'], ternary['area']
    else:
        N = ternary['N_out'] * binary['N_out'] / binary['N_in']  # ternary rate x binary recovery
        demand = ternary['F_out'] / binary['F_in']                # binary units needed for non-stop operation
        if operation_mode == 'continuous':
            area, utilization = ternary['area'] + demand*binary['area'], 1.0
        else:
            n_binary = max(1, math.ceil(demand - 1e-9))
            area, utilization = ternary['area'] + n_binary*binary['area'], demand/n_binary

    rate = N * 3600
    if not (np.isfinite(rate) and rate > 0 and np.isfinite(area)):
        return _infeasible_production()
    return {'rate': rate, 'area': area, 'specific_area': area/rate, 'binary_utilization': utilization}


def combine_production(parts, feasible=True):
    '''
    Two-product routes (solute separation): areas and specific areas are added (the molar energies of
    the two products are added, too: everything per 1 mol of each product); rate = area/specific_area
    (equivalent rate), binary utilization = lowest of the parts.
    '''
    if not feasible or any(not np.isfinite(p['specific_area']) for p in parts):
        return _infeasible_production()
    area = sum(p['area'] for p in parts)
    specific_area = sum(p['specific_area'] for p in parts)
    rate = area/specific_area if specific_area > 0 else float('nan')
    utilizations = [p['binary_utilization'] for p in parts if not _is_nan(p['binary_utilization'])]
    return {'rate': rate, 'area': area, 'specific_area': specific_area,
            'binary_utilization': min(utilizations) if utilizations else float('nan')}


def _tnf_solvent_consumption(n_stages, c_final, stage_cut, permeate):
    '''Dilution solvent of a ternary NF cascade per mol product (m3/mol).'''
    if not (c_final > 0) or not np.isfinite(n_stages):
        return float('inf')
    n_dil = max(n_stages-1, 0)
    if permeate:
        return (n_dil*(1-stage_cut)) / (stage_cut*c_final)
    return (n_dil*stage_cut) / ((1-stage_cut)*c_final)


### CONCENTRATION CHAINS ##########################################################################################

def _concentration_after_extraction(c_ext, c_target, idx, pm, pm_c, extractor_phase_solvent=None):
    '''
    Concentration of solute idx after extraction (from c_ext to c_target): evaporation, NF and coupled.
    extractor_phase_solvent: the product is in the extractor phase -> evaporation of that solvent only
    (no membrane data for it: NF infeasible, coupled = evaporation).
    '''
    inf = float('inf')
    r = {'E_eva': evaporation_energy(c_ext, c_target, pm, solvent=extractor_phase_solvent)}
    if extractor_phase_solvent is not None:
        r.update(sim=None, E_nf=inf, rec_nf=0, area_nf=inf, n_nf=inf,
                 E_cpld=r['E_eva'], rec_cpld=1, area_cpld=0, c_shift=c_ext,
                 E_cpld_nf=0, E_cpld_eva=r['E_eva'], n_cpld=0)
        return r
    # one binary NF simulation serves the coupled search and the NF-only route
    sim = simulate_binary_nf_cascade_for(c_ext, c_target, pm_c, index=idx)
    (r['E_cpld'], r['rec_cpld'], r['area_cpld'], r['c_shift'], r['E_cpld_nf'], r['E_cpld_eva'],
     r['n_cpld']) = coupled_binary_energy(c_ext, c_target, pm_c, index=idx, cascade_sim=sim)
    r['E_nf'], r['rec_nf'], r['area_nf'], r['n_nf'], _ = evaluate_binary_nf_cascade(sim, c_target)
    r['sim'] = sim
    return r


def _concentration_after_ternary_nf(E_ternary, c_t, c_target, idx, pm, pm_c):
    '''Concentration of solute idx after ternary NF (from c_t to c_target): evaporation, NF and coupled.'''
    r = {'E_eva': evaporation_energy(c_t, c_target, pm)}
    try:
        sim = simulate_binary_nf_cascade_for(c_t, c_target, pm_c, index=idx)
    except Exception:
        sim = None
    (r['E_cpld'], _, r['E_cpld_nf'], r['E_cpld_eva'], r['rec_cpld'], r['n_cpld'], r['area_cpld'],
     r['c_shift']) = coupled_binary_energy_after_ternary(E_ternary, c_t, c_target, idx, pm_c, cascade_sim=sim)
    try:
        if sim is None:
            raise SimulationError('NF cascade after ternary NF could not be simulated')
        r['E_nf'], r['rec_nf'], r['area_nf'], r['n_nf'], _ = evaluate_binary_nf_cascade(sim, c_target)
    except Exception:
        r['E_nf'], r['rec_nf'], r['area_nf'], r['n_nf'] = float('inf'), 0, float('inf'), float('inf')
    r['sim'] = sim
    return r


def _ternary_routes(E_t, ext, tnf):
    '''
    Molar energies of the routes of one solute (energy per mol of final product).
    ext / tnf: _concentration_after_extraction / _concentration_after_ternary_nf results.
    Losses of the concentration step are charged to the ternary step: E_ternary / recovery.
    '''
    inf = float('inf')
    e = {'ext-eva': ext['E_eva'], 'ext-nf': ext['E_nf'],
         'ext-cpld': ext['E_cpld'], 'ext-cpld (nf)': ext['E_cpld_nf'], 'ext-cpld (eva)': ext['E_cpld_eva'],
         'nf_ternary': E_t, 'nf-eva': E_t + tnf['E_eva']}
    if tnf['rec_nf'] == 0:
        e['nf-nf'], e['nf-nf (ternary)'] = inf, inf
    else:
        e['nf-nf (ternary)'] = E_t/tnf['rec_nf']
        e['nf-nf'] = e['nf-nf (ternary)'] + tnf['E_nf']
    if tnf['rec_cpld'] == 0:
        e['nf-cpld'], e['nf-cpld (ternary)'], e['nf-cpld (nf)'] = inf, inf, inf
    else:
        e['nf-cpld (ternary)'] = E_t/tnf['rec_cpld']
        e['nf-cpld'] = e['nf-cpld (ternary)'] + tnf['E_cpld']
        e['nf-cpld (nf)'] = e['nf-cpld (ternary)'] + tnf['E_cpld_nf']
    e['nf-cpld (eva)'] = tnf['E_cpld_eva']
    return e


def _route_productions(energies, train, ext, tnf, c_target, mode):
    '''route_production() of every route of one solute.'''
    def fin(key):
        return np.isfinite(energies[key])
    return {
        'ext-eva': route_production(fin('ext-eva'), None, None, mode),
        'ext-nf': route_production(fin('ext-nf'), None, binary_nf_flows(ext['sim'], c_target), mode),
        'ext-cpld': route_production(fin('ext-cpld'), None, binary_nf_flows(ext['sim'], ext['c_shift']), mode),
        'nf-eva': route_production(fin('nf-eva'), train, None, mode),
        'nf-nf': route_production(fin('nf-nf'), train, binary_nf_flows(tnf['sim'], c_target), mode),
        'nf-cpld': route_production(fin('nf-cpld'), train, binary_nf_flows(tnf['sim'], tnf['c_shift']), mode),
    }


def _clean_results(*dicts_and_defaults):
    for d, default in dicts_and_defaults:
        for key in d:
            if _is_nan(d[key]):
                d[key] = default


def _extraction_product_stages(case, n, m, just_impurity=False):
    '''
    Equilibrium stages of the extraction branch that delivers solute A / B (A-standard: A in branch 1 (n),
    B in branch 2 (m); B-standard: the reverse). inf: infeasible extraction (no case, failed or above
    MAX_EXTRACTION_STAGES); B is nan for impurity removal (the impurity is not a product).
    '''
    inf = float('inf')
    if case == 'A-standard':
        stages_A, stages_B = n, m
    elif case == 'B-standard':
        stages_A, stages_B = m, n
    else:
        stages_A, stages_B = inf, inf
    stages_A = float(stages_A) if not _is_nan(stages_A) else inf
    stages_B = float('nan') if just_impurity else (float(stages_B) if not _is_nan(stages_B) else inf)
    return stages_A, stages_B


def _extraction_logphi(pm):
    extractor = solvent_property('extractor',pm['solvent'])
    if extractor == 'Heptane':
        return extractor, pm['logPhi_heptane'][0], pm['logPhi_heptane'][1]
    elif extractor == 'Water':
        return extractor, pm['logPhi_water'][0], pm['logPhi_water'][1]
    raise ValueError(f'Unknown extractor solvent: {extractor}')


### MAIN FUNCTIONS ####################################################################################################
#
# Both return: molar_energies, recoveries, no_of_stages, areas, solv_c, production
#   molar_energies [J/mol of final product], recoveries [-], no_of_stages, solv_c [m3/mol]
#   production[route]: route_production() dict (rate, area, specific_area, binary_utilization)
#   areas[route] = production[route]['area'] (depends on pm['operation_mode'])
# pm_concentration: parameters of the binary NF concentration steps (e.g. another membrane: P, L, R);
#   default pm (same membrane as the ternary NF).
# Extraction: a product that ends up in the extractor phase is only concentrated by evaporation of the
#   extractor (no membrane data for it).

def solute_separation_energy(cfeed,c_ratio_t,pm,target_is_max=True,pm_concentration=None):
    '''
    Index 0: solute A
    Index 1: solute B
    Both solutes are products; energies, areas and specific areas of the two products are added,
    recoveries averaged.
    '''
    pm_c = pm if pm_concentration is None else pm_concentration
    mode = pm.get('operation_mode', DEFAULT_OPERATION_MODE)
    extractor, A_logPhi, B_logPhi = _extraction_logphi(pm)

    # Extraction for ternary separation
    case, cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, ext_recovery_A, ext_recovery_B, ext_n, ext_m, ext_solv_c_A, ext_solv_c_B = extraction_wrapper(cfeed,c_ratio_t,A_logPhi,B_logPhi,just_impurity=False)
    ext_stages_A, ext_stages_B = _extraction_product_stages(case, ext_n, ext_m)

    # Nanofiltration for ternary separation: retentate and permeate products
    tnf_ret = targeted_ternary_retentate_nf_cascade(cfeed,c_ratio_t,pm)
    tnf_per = targeted_ternary_permeate_nf_cascade(cfeed,c_ratio_t,pm)

    # Linking solutes and streams. The solute that prefers the extractor ends up in the extractor
    # phase (A-standard: B, B-standard: A)
    if case == 'A-standard':
        cA_from_ext, cB_from_ext = cA_1_final, cB_2_final
        A_phase, B_phase = None, extractor
    elif case == 'B-standard':
        cA_from_ext, cB_from_ext = cA_2_final, cB_1_final
        A_phase, B_phase = extractor, None
    else:
        cA_from_ext, cB_from_ext = 0.0, 0.0
        A_phase, B_phase = None, None

    A_permeate = pm['R'][0] < pm['R'][1]  # A is the retentate product if it is the better rejected one
    tnf_A, tnf_B = (tnf_per, tnf_ret) if A_permeate else (tnf_ret, tnf_per)
    E_ternaryA_tnf, recoveryA_tnf, areaA_tnf, nA_tnf, cA_from_tnf, stagesA_tnf = tnf_A
    E_ternaryB_tnf, recoveryB_tnf, areaB_tnf, nB_tnf, cB_from_tnf, stagesB_tnf = tnf_B

    # Binary concentration target
    if target_is_max:
        c_target_A = min(max(cA_from_ext,cB_from_ext,cA_from_tnf,cB_from_tnf),pm['solubility'][0])
        c_target_B = min(c_target_A,pm['solubility'][1])
    else:
        c_target_A = cfeed[0]
        c_target_B = cfeed[1]

    # Concentration processes
    extA = _concentration_after_extraction(cA_from_ext, c_target_A, 0, pm, pm_c, A_phase)
    extB = _concentration_after_extraction(cB_from_ext, c_target_B, 1, pm, pm_c, B_phase)
    tnfA = _concentration_after_ternary_nf(E_ternaryA_tnf, cA_from_tnf, c_target_A, 0, pm, pm_c)
    tnfB = _concentration_after_ternary_nf(E_ternaryB_tnf, cB_from_tnf, c_target_B, 1, pm, pm_c)

    # Energies: sum of the two products
    eA = _ternary_routes(E_ternaryA_tnf, extA, tnfA)
    eB = _ternary_routes(E_ternaryB_tnf, extB, tnfB)
    molar_energies = {key: eA[key] + eB[key] for key in eA}

    # Average recoveries
    recoveries = {
        'ext-eva': (ext_recovery_A + ext_recovery_B)/2,
        'ext-nf': (ext_recovery_A*extA['rec_nf'] + ext_recovery_B*extB['rec_nf'])/2,
        'ext-cpld': (ext_recovery_A*extA['rec_cpld'] + ext_recovery_B*extB['rec_cpld'])/2,
        'nf-eva': (recoveryA_tnf + recoveryB_tnf)/2,
        'nf-nf': (recoveryA_tnf*tnfA['rec_nf'] + recoveryB_tnf*tnfB['rec_nf'])/2,
        'nf-cpld': (recoveryA_tnf*tnfA['rec_cpld'] + recoveryB_tnf*tnfB['rec_cpld'])/2,
    }

    # Solvent consumption (both products)
    solv_c = {
        'tnf': _tnf_solvent_consumption(nA_tnf, cA_from_tnf, pm['stage_cut'], A_permeate)
               + _tnf_solvent_consumption(nB_tnf, cB_from_tnf, pm['stage_cut'], not A_permeate),
        'ext': ext_solv_c_A + ext_solv_c_B,
    }

    no_of_stages = {
        'ext-eva': 0,
        'ext-nf': extA['n_nf'] + extB['n_nf'],
        'ext-cpld': extA['n_cpld'] + extB['n_cpld'],
        'nf-eva': nA_tnf + nB_tnf,
        'nf-nf': nA_tnf + nB_tnf + tnfA['n_nf'] + tnfB['n_nf'],
        'nf-cpld': nA_tnf + nB_tnf + tnfA['n_cpld'] + tnfB['n_cpld'],
    }

    # Production rates and areas
    trainA = ternary_nf_train(nA_tnf, stagesA_tnf, cA_from_tnf, areaA_tnf, A_permeate) if np.isfinite(E_ternaryA_tnf) else None
    trainB = ternary_nf_train(nB_tnf, stagesB_tnf, cB_from_tnf, areaB_tnf, not A_permeate) if np.isfinite(E_ternaryB_tnf) else None
    prodA = _route_productions(eA, trainA, extA, tnfA, c_target_A, mode)
    prodB = _route_productions(eB, trainB, extB, tnfB, c_target_B, mode)
    production = {key: combine_production([prodA[key], prodB[key]], feasible=np.isfinite(molar_energies[key]))
                  for key in prodA}
    areas = {key: production[key]['area'] for key in production}

    _clean_results((molar_energies, float('inf')), (recoveries, 0), (no_of_stages, float('inf')),
                   (areas, float('inf')), (solv_c, float('inf')))
    # equilibrium stages of the extraction branch of each product (not a route; nan: not a product)
    no_of_stages['ext-A'], no_of_stages['ext-B'] = ext_stages_A, ext_stages_B
    return molar_energies, recoveries, no_of_stages, areas, solv_c, production


def impurity_removal_energy(cfeed,c_ratio_t,pm,target_is_max=True,pm_concentration=None):
    '''
    Index 0 / A: MAIN solute
    Index 1 / B: IMPURITY solute
    Only the main solute is concentrated after the ternary separation.
    '''
    pm_c = pm if pm_concentration is None else pm_concentration
    mode = pm.get('operation_mode', DEFAULT_OPERATION_MODE)
    extractor, A_logPhi, B_logPhi = _extraction_logphi(pm)

    # Extraction for ternary separation
    case, cA_1_final, cB_1_final, c_ratio_1_final, cA_2_final, cB_2_final, c_ratio_2_final, ext_recovery_A, ext_recovery_B, ext_n, ext_m, ext_solv_c_A, ext_solv_c_B = extraction_wrapper(cfeed,c_ratio_t,A_logPhi,B_logPhi,just_impurity=True)
    ext_stages_A, ext_stages_B = _extraction_product_stages(case, ext_n, ext_m, just_impurity=True)

    # Nanofiltration for ternary separation: main solute in the retentate if it is the better rejected one
    tnf_permeate = pm['R'][1] > pm['R'][0]
    if tnf_permeate:
        tnf_molar_energy, tnf_recovery, tnf_area, tnf_n_stages, tnf_c_final, tnf_stages = targeted_ternary_permeate_nf_cascade(cfeed,c_ratio_t,pm)
    else:
        tnf_molar_energy, tnf_recovery, tnf_area, tnf_n_stages, tnf_c_final, tnf_stages = targeted_ternary_retentate_nf_cascade(cfeed,c_ratio_t,pm)

    # Linking solutes and streams. B-standard: the main solute ends up in the extractor phase
    if case == 'A-standard':
        cA_from_ext, A_phase = cA_1_final, None
    elif case == 'B-standard':
        cA_from_ext, A_phase = cA_2_final, extractor
    else:
        cA_from_ext, A_phase = 0.0, None

    # Binary concentration target
    if target_is_max:
        c_target_A = min(max(cA_from_ext,tnf_c_final),pm['solubility'][0])
    else:
        c_target_A = cfeed[0]

    # Concentration processes
    ext = _concentration_after_extraction(cA_from_ext, c_target_A, 0, pm, pm_c, A_phase)
    tnf = _concentration_after_ternary_nf(tnf_molar_energy, tnf_c_final, c_target_A, 0, pm, pm_c)

    molar_energies = _ternary_routes(tnf_molar_energy, ext, tnf)

    recoveries = {
        'ext-eva': ext_recovery_A,
        'ext-nf': ext_recovery_A*ext['rec_nf'],
        'ext-cpld': ext_recovery_A*ext['rec_cpld'],
        'nf-eva': tnf_recovery,
        'nf-nf': tnf_recovery*tnf['rec_nf'],
        'nf-cpld': tnf_recovery*tnf['rec_cpld'],
    }

    solv_c = {'tnf': _tnf_solvent_consumption(tnf_n_stages, tnf_c_final, pm['stage_cut'], tnf_permeate),
              'ext': ext_solv_c_A}

    no_of_stages = {
        'ext-eva': 0,
        'ext-nf': ext['n_nf'],
        'ext-cpld': ext['n_cpld'],
        'nf-eva': tnf_n_stages,
        'nf-nf': tnf_n_stages + tnf['n_nf'],
        'nf-cpld': tnf_n_stages + tnf['n_cpld'],
    }

    # Production rates and areas
    train = ternary_nf_train(tnf_n_stages, tnf_stages, tnf_c_final, tnf_area, tnf_permeate) if np.isfinite(tnf_molar_energy) else None
    production = _route_productions(molar_energies, train, ext, tnf, c_target_A, mode)
    areas = {key: production[key]['area'] for key in production}

    _clean_results((molar_energies, float('inf')), (recoveries, 0), (no_of_stages, float('inf')),
                   (areas, float('inf')), (solv_c, float('inf')))
    # equilibrium stages of the extraction branch of each product (not a route; nan: not a product)
    no_of_stages['ext-A'], no_of_stages['ext-B'] = ext_stages_A, ext_stages_B
    return molar_energies, recoveries, no_of_stages, areas, solv_c, production


def ternary_inf_data_preprocessing(file_path):
    file_df = pd.read_csv(file_path)
    for i in range(len(file_df)):
        if file_df['ext_coupled_energy'].iloc[i] == float('inf') and file_df['nf_coupled_energy'].iloc[i] == float('inf'):
            file_df.loc[i, 'best_ternary'] = 'none'
            file_df.loc[i, 'best_configuration'] = 'none'
    file_df.to_csv(file_path, index=False)

#### SUSTAINABILITY CALCULATIONS ###################################################


def ternary_techno_data_processing(file_path):
    data_df = pd.read_csv(file_path)

    data_length = len(data_df['solute1_solute_calculated_rejection'])

    recovery_reference = np.zeros(data_length)
    e_heat_best = np.zeros(data_length)
    e_electricity_best = np.zeros(data_length)
    recovery_best = np.zeros(data_length)

    for i in range(data_length):
        recovery_reference[i] = data_df.loc[i, 'ext_evap_recovery']

        if data_df.loc[i, 'best_ternary'] == 'nanofiltration':
            e_heat_best[i] = data_df.loc[i, 'nf_coupled_evap_energy']
            e_electricity_best[i] = data_df.loc[i, 'nf_coupled_energy'] - data_df.loc[i, 'nf_coupled_evap_energy']
            recovery_best[i] = data_df.loc[i, 'nf_coupled_recovery']
            
        elif data_df.loc[i, 'best_ternary'] == 'extraction':
            e_heat_best[i] = data_df.loc[i, 'ext_coupled_evap_energy']
            e_electricity_best[i] = data_df.loc[i, 'ext_coupled_nf_energy']
            recovery_best[i] = data_df.loc[i, 'ext_coupled_recovery']

        else:
            e_heat_best[i] = data_df.loc[i, 'ext_coupled_evap_energy']
            e_electricity_best[i] = 0
            recovery_best[i] = data_df.loc[i, 'ext_evap_recovery']

        if np.isnan(e_electricity_best[i]):
            e_electricity_best[i] = float('inf')

    data_df['e_heat_best'] = e_heat_best
    data_df['e_electricity_best'] = e_electricity_best
    data_df['e_heat_reference'] = data_df['ext_evap_energy']
    data_df['recovery_best'] = recovery_best
    data_df['recovery_reference'] = recovery_reference

    data_df.to_csv(file_path, index=False)


def binary_techno_data_processing(c, file_path):
    data_df = pd.read_csv(file_path)

    data_length = len(data_df['solute_calculated_rejection'])

    recovery_reference = np.zeros(data_length)
    e_heat_best = np.zeros(data_length)
    e_electricity_best = np.zeros(data_length)
    recovery_best = np.zeros(data_length)

    for i in range(data_length):
        recovery_reference[i] = 1
        if data_df.loc[i, 'best_configuration'] == 'nanofiltration':
            e_heat_best[i] = 0
            e_electricity_best[i] = data_df.loc[i, 'nf_energy']
            recovery_best[i] = data_df.loc[i, 'nf_recovery']

        elif data_df.loc[i, 'best_configuration'] == 'evaporation':
            e_heat_best[i] = data_df.loc[i, 'evap_energy']
            e_electricity_best[i] = 0
            recovery_best[i] = 1
        
        elif data_df.loc[i, 'best_configuration'] == 'coupled':
            e_heat_best[i] = data_df.loc[i, 'coupled_evap_energy']
            e_electricity_best[i] = data_df.loc[i, 'coupled_nf_energy']
            recovery_best[i] = data_df.loc[i, 'coupled_recovery']

        else:
            e_heat_best[i] = data_df.loc[i, 'evap_energy']
            e_electricity_best[i] = 0
            recovery_best[i] = 1            

    data_df['e_heat_best'] = e_heat_best
    data_df['e_electricity_best'] = e_electricity_best
    data_df['e_heat_reference'] = data_df['evap_energy']
    data_df['recovery_best'] = recovery_best
    data_df['recovery_reference'] = recovery_reference

    data_df.to_csv(file_path, index=False)


def binary_cost_and_co2_calculation(energy_heat_ref,energy_heat_opt,energy_elec_opt,area_opt,cost_heat,cost_elec,cost_membrane,co2eq_heat,co2eq_elec,co2eq_membrane,membrane_lifetime,prod_rate,specific_area=None):
    '''
    specific_area (optional, array-compatible): membrane area per production rate [m2 / (mol/time unit of
    membrane_lifetime)], e.g. the TEA 'specific_area' columns; if given, it replaces area_opt / prod_rate.
    cost has to be in USD/kWh and USD/m2
    co2eq has to be in kg/kWh and kg/m2
    membrane lifetime in s
    production rate in kg/s

    mol product per membrane [mol/1]: lifetime*prod_rate
    membrane per mol prod [1/mol]: 1 / (lifetime*prod_rate)
    m2 membrane per mol prod [m2/mol]: total_area / (lifetime*prod_rate)

    array-compatible
    '''
    # CONVERTING TO JOULE REFERENCE
    cost_heat = cost_heat / 3600000
    cost_elec = cost_elec / 3600000
    co2eq_heat = co2eq_heat / 3600000
    co2eq_elec = co2eq_elec / 3600000

    # CALCULATIONS

    if specific_area is not None:
        membrane_cost_per_mol_product = membrane_specific_cost(cost_membrane, specific_area, membrane_lifetime)
        membrane_co2eq_per_mol_product = membrane_specific_cost(co2eq_membrane, specific_area, membrane_lifetime)
    else:
        membrane_cost_per_mol_product = (cost_membrane * area_opt) / (membrane_lifetime * prod_rate)
        membrane_co2eq_per_mol_product = (co2eq_membrane * area_opt) / (membrane_lifetime * prod_rate)

    reference_co2 = co2eq_heat*energy_heat_ref
    novel_co2 = co2eq_heat*energy_heat_opt + co2eq_elec*energy_elec_opt + membrane_co2eq_per_mol_product
    co2eq_reduction = np.divide((reference_co2-novel_co2),reference_co2)

    reference_cost = cost_heat*energy_heat_ref
    novel_cost = cost_heat*energy_heat_opt + cost_elec*energy_elec_opt + membrane_cost_per_mol_product
    cost_reduction = np.divide((reference_cost-novel_cost),reference_cost)

    i = 0
    for _ in co2eq_reduction:
        if co2eq_reduction[i] < 0:
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and novel_co2[i] == float('inf'):
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and np.isnan(novel_co2[i]):
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and novel_co2[i] != float('inf') and not np.isnan(novel_co2[i]):
            co2eq_reduction[i] = 1
        
        if np.isnan(co2eq_reduction[i]) or co2eq_reduction[i] == float('inf'):
            co2eq_reduction[i] = 0
        i += 1

    i = 0
    for _ in cost_reduction:
        if cost_reduction[i] < 0:
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and novel_cost[i] == float('inf'):
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and np.isnan(novel_cost[i]):
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and novel_cost[i] != float('inf') and not np.isnan(novel_cost[i]):
            cost_reduction[i] = 1
        
        if np.isnan(cost_reduction[i]) or cost_reduction[i] == float('inf'):
            cost_reduction[i] = 0
        i += 1

    return cost_reduction, co2eq_reduction


def membrane_specific_cost(unit_cost, specific_area, membrane_lifetime):
    '''
    Membrane cost (or CO2eq) per mol product: unit_cost [per m2] * specific_area [m2 h/mol] / lifetime [h].
    Zero specific area (no membrane) -> 0; array-compatible.
    '''
    specific_area = np.asarray(specific_area, dtype=float)
    with np.errstate(invalid='ignore'):
        cost = np.where(specific_area == 0, 0.0, unit_cost * specific_area / membrane_lifetime)
    return cost if cost.ndim else float(cost)

def ternary_cost_and_co2_calculation(best_ternary,nf_area,ext_area,energy_heat_ref,energy_heat_opt,energy_elec_opt,cost_heat,cost_elec,cost_membrane,co2eq_heat,co2eq_elec,co2eq_membrane,membrane_lifetime,prod_rate,nf_specific_area=None,ext_specific_area=None):
    '''
    nf_specific_area, ext_specific_area (optional): membrane area per production rate of the NF / extraction
    route [m2 / (mol/h)], e.g. the TEA '*_coupled_specific_area' columns; if given, they replace area / prod_rate.
    cost has to be in USD/kWh and USD/m2
    co2eq has to be in kg/kWh and kg/m2
    membrane lifetime in h
    production rate in kg/h

    array-compatible
    '''
    # CONVERTING TO JOULE REFERENCE
    cost_heat = cost_heat / 3600000
    cost_elec = cost_elec / 3600000
    co2eq_heat = co2eq_heat / 3600000
    co2eq_elec = co2eq_elec / 3600000

    # AREAS

    area_opt = np.zeros(len(best_ternary))
    for i in range(len(best_ternary)):
        if best_ternary.iloc[i] == 'nanofiltration':
            area_opt[i] = nf_area.iloc[i]
        else:
            area_opt[i] = ext_area.iloc[i]

    # CALCULATIONS

    if nf_specific_area is not None and ext_specific_area is not None:
        specific_area = np.where(np.asarray(best_ternary) == 'nanofiltration', np.asarray(nf_specific_area, dtype=float),
                                 np.asarray(ext_specific_area, dtype=float))
        membrane_cost_per_mol_product = membrane_specific_cost(cost_membrane, specific_area, membrane_lifetime)
        membrane_co2eq_per_mol_product = membrane_specific_cost(co2eq_membrane, specific_area, membrane_lifetime)
    else:
        membrane_cost_per_mol_product = (cost_membrane * area_opt) / (membrane_lifetime * prod_rate)
        membrane_co2eq_per_mol_product = (co2eq_membrane * area_opt) / (membrane_lifetime * prod_rate)

    reference_co2 = co2eq_heat*energy_heat_ref
    novel_co2 = co2eq_heat*energy_heat_opt + co2eq_elec*energy_elec_opt + membrane_co2eq_per_mol_product
    co2eq_reduction = np.divide((reference_co2-novel_co2),reference_co2)

    reference_cost = cost_heat*energy_heat_ref
    novel_cost = cost_heat*energy_heat_opt + cost_elec*energy_elec_opt + membrane_cost_per_mol_product
    cost_reduction = np.divide((reference_cost-novel_cost),reference_cost)

    i = 0
    for _ in co2eq_reduction:
        if co2eq_reduction[i] < 0:
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and novel_co2[i] == float('inf'):
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and np.isnan(novel_co2[i]):
            co2eq_reduction[i] = 0
        elif np.isnan(co2eq_reduction[i]) and novel_co2[i] != float('inf') and not np.isnan(novel_co2[i]):
            co2eq_reduction[i] = 1
        
        if np.isnan(co2eq_reduction[i]) or co2eq_reduction[i] == float('inf'):
            co2eq_reduction[i] = 0
        i += 1

    i = 0
    for _ in cost_reduction:
        if cost_reduction[i] < 0:
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and novel_cost[i] == float('inf'):
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and np.isnan(novel_cost[i]):
            cost_reduction[i] = 0
        elif np.isnan(cost_reduction[i]) and novel_cost[i] != float('inf') and not np.isnan(novel_cost[i]):
            cost_reduction[i] = 1
        
        if np.isnan(cost_reduction[i]) or cost_reduction[i] == float('inf'):
            cost_reduction[i] = 0
        i += 1

    return cost_reduction, co2eq_reduction