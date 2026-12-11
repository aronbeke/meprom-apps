'''
Optimization screening layer on top of the appdata TEA (appdata_tea.py).

ONLY IMPLEMENTED FOR separation_type = 'impurity_removal' (main solute = index 0, impurity = index 1;
concentration after the ternary step considers the main solute only, as in the TEA).

For every record of a TEA results file:
  1. If ternary nanofiltration (TNF) was feasible in the TEA (finite nf_ternary_energy), the TNF
     superstructure is optimized: minimize the molar energy of the main solute subject to
     SF >= cratio_target / cratio_0.
       - product in the retentate if R1 >= R2 (as in the TEA), otherwise in the permeate
       - feed flow rate and feed concentrations as in the TEA
       - total dilution <= --dilution-cap-factor (2) x the dilution of the TEA cascade at the TEA
         stage number (the TEA dilutes every intermediate stage back to the stage feed flow)
       - max. number of stages = TEA ternary stages + 1, elements per stage = TEA (3)
       - up to --full-superstructure-max-stages (3) stages: full superstructure; more stages: simple
         recycle cascade (product stream forwarded to the next stage, the other stream partly
         recycled to the previous stage, the product leaves the last stage); also for step 2
  2. The concentration step after TNF (target: main-solute feed concentration, as in the TEA with
     target_is_max=False) is re-evaluated with the optimized TNF outlet as input:
       - evaporation is always evaluated (analytic)
       - the binary NF concentration cascade is optimized (--conc-mode) for a few NF exit
         concentrations, the rest by evaporation (coupled NF + evaporation, as in the TEA)
  3. All TEA performance metrics are recalculated for the optimized NF route and compared to the
     TEA NF route and to the TEA extraction route. Membrane cost / GWP per mol product use the
     production rate of the route (as in the TEA): the optimized concentration step is designed for
     the actual TNF product flow, so it runs non-stop (binary utilization 1; the TEA operation mode
     only matters for the TEA routes, whose specific membrane areas are taken from the TEA file).
     The concentration step uses the TEA concentration membrane (best_membrane_binary if the TEA
     used it, see concentration_membrane_source; otherwise the ternary membrane).

  TEA consistency: the TNF feed concentrations are those the TEA cascade actually used (the TEA
  halves them when the first stage exceeds 95 % of a solubility; opt_feed_scale), bulk concentrations
  are limited to --solubility-limit x solubility, and the dilution cap contains the TEA design.

  Records where TNF was infeasible are kept (opt_status = 'tnf_infeasible'), without optimization.
  Records whose allowed number of stages exceeds --max-opt-stages get the TEA NF results copied
  into the opt_ columns (opt_status = 'tea_copied_stage_cap').

Membrane model: --sd-model classical (default, same as the TEA node model) or simplified
(J = L(Cm - Cp)). Solute permeances are inferred from the predicted rejections at
--rejection-pressure (default 30 bar, as in appdata_tea_input_generator.py) with the inversion that
belongs to the chosen model.

Output units: SI, see units.md.

Usage:
  python appdata_opti_screening.py [n_processes] [--cratio-0 10] [--cratio-target 100]     # default sample
  python appdata_opti_screening.py <dset1> <dset2> [n_processes] [--n-samples 0] ...    # one pair
Sample (pairs, solvents, ratios, pairs per dataset pair, seed): SAMPLE_* below / --pairs, --solvents, --cratio-*, --n-samples, --sample-seed.

Needs pyomo + ipopt (no rdkit). Input:  results_appdata/tea/<dset1>_<dset2>_<solvent>_<c0>_to_<ct><tags>_results.csv
                                Output: results_appdata/tea_opti/<same name>_opti.csv
(<tags>: --tea-tags, the option tags of appdata_tea.py result files, e.g. '_contop'; default none)
TEA files must contain the production-rate columns of the current TEA (regenerate older files).
'''
import os
import argparse
import warnings
import contextlib
import traceback
import time
import zlib

import numpy as np
import pandas as pd

SEPARATION_TYPE = 'impurity_removal'

# ---------------------------------------------------------------------------------------------
# TEA constants (copied from model/dataset_calculations.py, model/energetics.py and
# appdata_tea_input_generator.py so that this script does not depend on rdkit; keep in sync)
# ---------------------------------------------------------------------------------------------

HEAT_INTEGRATION_EFF = 0.5
EVAP_EFF = 2.6
TEA_P0 = 3e6            # Pa, TEA feed pressure
TEA_A = 40.0            # m2 per element
TEA_N_ELEMENTS = 3      # elements per stage
TEA_STAGE_CUT = 0.75
TEA_T = 293.0           # K (TEA node model and input generator)
PUMP_EFF = 0.85
MAX_REFERENCE_CONCENTRATION = 10  # mol/m3
RG = 8.314

electricity_kg_co2_eq = {'EUR': 0.430, 'USA': 0.438, 'IND': 1.222, 'CHN': 0.899}  # / kWh
heat_kg_co2_eq = {'EUR': 0.457, 'USA': 0.457, 'IND': 0.457, 'CHN': 0.457}
electricity_usd = {'EUR': 0.449, 'USA': 0.146, 'IND': 0.117, 'CHN': 0.088}
heat_usd = {'EUR': 0.194, 'USA': 0.053, 'IND': 0.060, 'CHN': 0.045}
co2eq_membrane = 5.357  # kg CO2eq/m2
cost_membrane = 500     # USD/m2
membrane_lifetime = 8766  # h

SOLVENTS = ['Acetone', 'Acetonitrile', 'Ethanol', 'Methanol', 'Dimethyl formamide', 'Ethyl acetate',
            'Methyl tetrahydrofuran', 'Toluene', 'Water']

# unit conversions from the optimization model (m3/h, bar) to SI output
H = 3600.0   # s/h
BAR = 1e5    # Pa/bar

_SOLVENT_TABLE = None


def solvent_property(prop, solvent, path='data/appdata/solvents_appcat.csv'):
    global _SOLVENT_TABLE
    if _SOLVENT_TABLE is None:
        _SOLVENT_TABLE = pd.read_csv(path)
    return _SOLVENT_TABLE[_SOLVENT_TABLE['solvent'] == solvent][prop].iloc[0]


def evaporation_energy(c0, ctarget, solvent):
    '''Same as model.energetics.evaporation_energy (impurity removal), J/mol of main solute.'''
    if ctarget <= c0:
        return 0.0
    if c0 <= 0 or not np.isfinite(c0):
        return float('inf')
    rho = solvent_property('density', solvent)
    M = solvent_property('molar_mass', solvent)
    dH = solvent_property('heat_of_evaporation', solvent)
    return (1 - HEAT_INTEGRATION_EFF) * (1 / EVAP_EFF) * (rho / M) * ((1 / c0) - (1 / ctarget)) * dH


def reduction_calculation(e_ref, e_novel):
    '''Same as model.dataset_calculations.reduction_calculation.'''
    if e_ref == 0:
        return 0
    elif e_ref == float('inf') and e_novel != e_ref:
        return 1
    elif e_ref == float('inf') and e_novel == float('inf'):
        return 0
    else:
        return max(0, (e_ref - e_novel) / e_ref)


def is_equal(A, B):
    if A == float('inf') or B == float('inf'):
        return False
    elif B == 0 and A == 0:
        return True
    elif B == 0 and A != 0:
        return False
    return abs(A - B) / B < 0.001


def _finite(x):
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------------------------
# TEA reproduction helpers
# ---------------------------------------------------------------------------------------------

def tea_feed_concentrations(row, cratio_0):
    '''Feed concentrations (mol/m3) exactly as in model.dataset_calculations._ternary_separation_row.'''
    ref = min(0.25 * row['solute_solubility_1'], 0.25 * row['solute_solubility_2'], MAX_REFERENCE_CONCENTRATION)
    if cratio_0 >= 1:
        return [ref, ref / cratio_0]
    return [cratio_0 * ref, ref]


def tea_feed_scale(row, c_feed, F_feed):
    '''
    Factor of the feed concentrations the TEA ternary NF actually used. The TEA cascades halve both
    feed concentrations (repeatedly) while the first-stage product exceeds 95 % of a solubility
    (energetics.targeted_ternary_*_nf_cascade); the concentration target stays the original feed
    concentration. Recovered from the TEA columns: rate / (F0_ref * recovery) = used main-solute feed.
    '''
    rate, rec = row.get('nf_evap_production_rate', float('nan')), row['nf_evap_recovery']
    if not (_finite(rate) and _finite(rec) and rec > 0 and rate > 0 and F_feed > 0 and c_feed[0] > 0):
        return 1.0
    ratio = rate / 3600 / (F_feed * rec * c_feed[0])
    return float(min(1.0, 2.0 ** np.round(np.log2(ratio))))


def tea_tnf_dilution(n_stages, F_feed, product):
    '''
    Total dilution of the TEA ternary NF cascade with n_stages stages [m3/s], same stage-cut estimate as
    energetics._tnf_solvent_consumption: every stage but the last is diluted back to the stage feed flow
    F_feed by the lost stream (retentate product: the permeate, stage_cut*F_feed; permeate product: the
    retentate, (1-stage_cut)*F_feed).
    '''
    if not _finite(n_stages):
        return 0.0
    lost = TEA_STAGE_CUT if product == 'retentate' else 1 - TEA_STAGE_CUT
    return max(int(n_stages) - 1, 0) * lost * F_feed


def tea_feed_flow(permeance):
    '''TEA stage feed flow F0_ref = P*A*n_elements*p0/stage_cut, in m3/s.'''
    return permeance * TEA_A * TEA_N_ELEMENTS * TEA_P0 / TEA_STAGE_CUT


def tea_nf_best_configuration(row):
    '''Best route among the nanofiltration-ternary options of the TEA (same logic as the TEA).'''
    e = row['nf_coupled_energy']
    if not _finite(e):
        return 'none'
    if is_equal(e, row['nf_coupled_ternary_energy']):
        return 'nanofiltration-none'
    if is_equal(e, row['nf_nf_energy']):
        return 'nanofiltration-nanofiltration'
    if is_equal(e, row['nf_evap_energy']):
        return 'nanofiltration-evaporation'
    return 'nanofiltration-coupled'


def tea_concentration_stages(row, nf_config):
    '''Number of NF concentration stages after TNF in the TEA route (0 if no NF concentration).'''
    n_tnf = row['nf_evap_no_stages']
    if nf_config == 'nanofiltration-nanofiltration':
        n = row['nf_nf_no_stages'] - n_tnf
    elif nf_config == 'nanofiltration-coupled':
        n = row['nf_coupled_no_stages'] - n_tnf
    else:
        n = 0
    return int(n) if _finite(n) else 0


# TEA columns this script needs beyond the energies (current TEA output)
REQUIRED_TEA_COLUMNS = ['nf_coupled_specific_area', 'nf_coupled_production_rate', 'nf_coupled_binary_utilization',
                        'concentration_membrane_source']


def membrane_per_mol(unit_cost, specific_area):
    '''Same as model.energetics.membrane_specific_cost: unit cost [/m2] * specific area [m2 h/mol] / lifetime [h].'''
    if specific_area == 0:
        return 0.0
    return unit_cost * specific_area / membrane_lifetime


def sustainability_reductions(record, prefix, ext_evap_energy, nf_elec_energy, evap_heat_energy, specific_area):
    '''
    GWP and cost reductions vs the extraction-evaporation reference, as in the TEA.
    specific_area: membrane area / production rate of the route [m2 h/mol].
    '''
    membrane_co2 = membrane_per_mol(co2eq_membrane, specific_area)
    membrane_cost = membrane_per_mol(cost_membrane, specific_area)
    for key in electricity_kg_co2_eq:
        ref = (heat_kg_co2_eq[key] / 3.6e6) * ext_evap_energy
        novel = (electricity_kg_co2_eq[key] / 3.6e6) * nf_elec_energy + (heat_kg_co2_eq[key] / 3.6e6) * evap_heat_energy + membrane_co2
        record[prefix + key + '_gwp_reduction'] = reduction_calculation(ref, novel)
    for key in electricity_usd:
        ref = (heat_usd[key] / 3.6e6) * ext_evap_energy
        novel = (electricity_usd[key] / 3.6e6) * nf_elec_energy + (heat_usd[key] / 3.6e6) * evap_heat_energy + membrane_cost
        record[prefix + key + '_cost_reduction'] = reduction_calculation(ref, novel)


# ---------------------------------------------------------------------------------------------
# Solute permeance inference
# ---------------------------------------------------------------------------------------------

def infer_solute_permeance(rejection, molar_volume, permeance, dp, T, sd_model):
    '''
    Solute permeance (m/s) from a rejection predicted at dp (Pa), solvent permeance in m3/m2sPa,
    neglecting osmotic pressure and concentration polarization (intrinsic rejection).
      classical:  same as model.energetics.solute_permeance_from_rejection (used by the TEA input generator)
      simplified: R = Jv/(Jv+L) -> L = Jv(1-R)/R, Jv = P*dp; R clipped to [1e-3, 0.99999]
    Returns nan if the rejection cannot be represented by the model.
    '''
    if sd_model == 'classical':
        e = np.exp(-molar_volume / (RG * T) * dp)
        denom = 1 + e * (rejection - 1)
        L = permeance * dp * (1 - rejection) / denom if denom > 0 else float('nan')
    else:
        R = float(np.clip(rejection, 1e-3, 0.99999))
        L = permeance * dp * (1 - R) / R
    return L if (np.isfinite(L) and L >= 0) else float('nan')  # L = 0: fully rejected (R = 1)


# ---------------------------------------------------------------------------------------------
# Optimization problem construction (optimization model units: m3/h, bar, mol/m3, m2)
# ---------------------------------------------------------------------------------------------

def build_pm(row, solute_idx, c_feed, F_feed_h, F_dil_feed_h, n_stages, product, args, membrane='ternary',
             recovery_lb=0.0):
    '''
    Parameter dictionaries (pm for pyomo, pm_sim for simulation) in the format of
    optimization.opti_initialize.load_problem.
    solute_idx: list of TEA solute indices in the problem (0: main, 1: impurity)
    F_feed_h, F_dil_feed_h: m3/h
    membrane: 'ternary' (TEA ternary membrane) or 'binary' (best_membrane_binary; main solute only)
    '''
    if membrane == 'binary':
        assert list(solute_idx) == [0], 'the binary membrane only has main-solute parameters'
        permeance = row['permeance_binary']
        L_list = [row['_opt_L_binary_1']]
        rej_list = [row['solute_rejection_binary_1']]
    else:
        permeance = row['permeance']
        L_list = [row['_opt_L_%d' % (i + 1)] for i in solute_idx]
        rej_list = [row['solute_rejection_%d' % (i + 1)] for i in solute_idx]
    P0 = permeance * 3600 * 1e5  # m3/m2sPa -> m3/m2hbar
    pm = {
        'F_feed': F_feed_h,
        'F_dil_feed': F_dil_feed_h,
        'A': TEA_A,
        'l_module': 0.97,
        'eta': row['solvent_viscosity'] * 3600,  # Pa s -> kg/mh
        'l_mesh': 0.00327,
        'df': 0.00033,
        'theta': 1.83259571,
        'n_env': 28,
        'b_env': 0.85,
        'h': 0.0007,
        'rho': row['solvent_density'],
        'T': TEA_T,
        'dp_max': TEA_P0 / 1e5,  # bar
        'pump_eff': PUMP_EFF,
        'pex_eff': args.pex_eff,
        'P0': P0,
        'P1': 0,
        'b0': 0.20,
        'pressure_drop': False,  # TEA does not consider pressure drop
        'model_x': args.pressure_exchange,
        'k_mass_fix': 1e-4 * 3600,
        'relax': True,
        'transport_model': 'sd',
        'sd_variant': args.sd_model,
        'sf': False,
    }
    pm['F_lim'] = pm['F_feed'] + pm['F_dil_feed']
    pm['Di_list'] = [row['solute_diffusivity_%d' % (i + 1)] * 3600 for i in solute_idx]  # m2/s -> m2/h
    pm['nu_list'] = [row['solute_molar_volume_%d' % (i + 1)] for i in solute_idx]        # m3/mol
    # upper bound of the bulk concentrations (screening-only key, see adjust_model)
    pm['c_solubility_ub'] = ([args.solubility_limit * row['solute_solubility_%d' % (i + 1)] for i in solute_idx]
                             if args.solubility_limit > 0 else None)
    pm['c_feed'] = list(c_feed)
    pm['concentration_factor_cap'] = getattr(args, 'concentration_factor_cap', 20.0)  # see adjust_model
    pm['stage_cut_max'] = getattr(args, 'stage_cut_max', 0.85)  # Fp <= stage_cut_max * F0 per stage (opti_model)
    # total solute mass concentration limit of every bulk concentration, kg/m3 = g/L (0: off; see adjust_model)
    pm['mass_concentration_max'] = getattr(args, 'mass_concentration_max', 0.0)
    pm['solute_mw'] = [row['solute_mw_%d' % (i + 1)] for i in solute_idx]                   # kg/mol
    pm['c_feed_dict'] = {i: c for i, c in enumerate(c_feed)}
    pm['ns'] = len(c_feed)
    pm['ne'] = TEA_N_ELEMENTS
    pm['nst'] = n_stages
    pm['nk'] = 6
    pm['nn'] = 10
    pm['fixed_k_mass'] = False
    pm['Li_list'] = [L * 3600 for L in L_list]  # m/s -> m/h
    pm['recovery_lb'] = recovery_lb  # lower bound of the main-solute product recovery (see adjust_model)
    pm['Rej_list'] = rej_list

    # main solute is always index 0 within the problem
    if pm['ns'] == 1:
        pm['rejected_solute_idx'], pm['permeating_solute_idx'] = 0, 0
    elif product == 'retentate':
        pm['rejected_solute_idx'], pm['permeating_solute_idx'] = 0, 1
    else:
        pm['rejected_solute_idx'], pm['permeating_solute_idx'] = 1, 0

    pm_sim = pm.copy()
    pm_sim['P0'] = pm_sim['P0'] / 1e5
    pm_sim['P1'] = pm_sim['P1'] / 1e10
    pm_sim['dp_max'] = pm_sim['dp_max'] * 1e5
    return pm, pm_sim


def adjust_model(model, pm, product, sf_target, no_dilution):
    '''
    Problem-specific modifications of the generic NFSystem_model (base code left untouched):
    variable bounds scaled to this problem, permeate-product objective, no-dilution fixing.
    '''
    from pyomo.environ import Var, Objective, ConstraintList

    # concentration cap of every concentration variable, also inside the elements (node and membrane-surface
    # concentrations): concentration_factor_cap x the highest feed concentration (default 20; --concentration-factor-cap).
    # cap <= 0: no artificial cap (bulk concentrations still limited by the solubilities, see below)
    cf_cap = pm.get('concentration_factor_cap', 20.0)
    c_ub = max(50.0, cf_cap * max(pm['c_feed'])) if cf_cap > 0 else None
    conc_names = {'C0', 'Cr', 'Cp', 'Cm', 'retentate_concentration', 'permeate_concentration'}
    # bulk concentrations (not the membrane surface, as in the TEA check) limited by the solubilities
    bulk_names = conc_names - {'Cm'}
    sol_ub = pm.get('c_solubility_ub')
    unbounded = {'power', 'retentate_molar_power', 'permeate_molar_power', 'Psi_Lambda', 'Psi_Pi', 'Psi_d', 'Psi_f'}
    sf_names = {'retentate_separation_factor', 'permeate_separation_factor'}
    sf_ub = max(1000.0, 10.0 * sf_target) if sf_target else 1000.0
    A_node = pm['A'] / pm['nn']

    for v in model.component_data_objects(Var, descend_into=True):
        name = v.parent_component().local_name
        if name in conc_names:
            ub = c_ub
            if sol_ub is not None and name in bulk_names and v.index() in range(len(sol_ub)):
                ub = sol_ub[v.index()] if ub is None else min(ub, sol_ub[v.index()])
            v.setub(ub)
        elif name == 'J':
            v.setub(pm['F_lim'] * c_ub / A_node if c_ub is not None else None)
        elif name in unbounded:
            v.setub(None)
        elif name in sf_names:
            v.setub(sf_ub)
        elif name == 'P':
            v.setub(max(0.008, 2.0 * pm['P0']))

    # model validity: total solute mass concentration sum_s c_s * MW_s <= mass_concentration_max (g/L) for every bulk
    # concentration (stage inlets, element nodes, retentate, permeate, products; the membrane-surface concentration
    # Cm is left to the polarization model). Dilute-solution assumptions of the transport model (ideal osmotic
    # pressure, solvent viscosity and mass-transfer correlations) no longer hold at higher concentrations; a stage-cut
    # limit alone does not bound them, since recycle loops can concentrate the solutes over many passes.
    m_max = pm.get('mass_concentration_max', 0.0)
    if m_max and m_max > 0:
        mw = pm['solute_mw']
        model.mass_concentration_limit = ConstraintList()
        for comp in list(model.component_objects(Var, descend_into=True)):
            if comp.local_name not in bulk_names:
                continue
            for i in range(len(mw)):   # per-solute bound implied by the limit (helps IPOPT)
                if comp[i].ub is None or comp[i].ub > m_max / mw[i]:
                    comp[i].setub(m_max / mw[i])
            model.mass_concentration_limit.add(sum(comp[i] * mw[i] for i in range(len(mw))) <= m_max)

    # product recovery > 0: molar_power * recovery == power is otherwise satisfied by a degenerate
    # zero-flow / zero-pressure point with zero recovery ("zero energy")
    if pm.get('recovery_lb', 0) > 0:
        (model.retentate_recovery if product == 'retentate' else model.permeate_recovery)[0].setlb(pm['recovery_lb'])

    if product == 'permeate':
        model.del_component(model.obj)
        model.obj = Objective(expr=model.permeate_molar_power[0])

    if no_dilution:
        for i in pm['stages']:
            model.d[i].fix(0.0)
            model.dNorm[i].fix(0.0)
    return model


def restricted_superstructure(n, args):
    '''True if the n-stage problem uses the simple recycle cascade instead of the full superstructure.'''
    return n > args.full_superstructure_max_stages


def restrict_superstructure(model, pm, product):
    '''
    Simple recycle cascade (fixes the routing variables of the superstructure):
      - the feed enters stage 0, the product stream of stage i is sent completely to stage i+1
        (retentate product: retentate; permeate product: permeate), so the product leaves the last stage;
      - an arbitrary fraction of the other stream of stage i >= 1 is recycled to the feed of stage i-1,
        the rest leaves the system (waste outlet);
      - dilution (if allowed) may enter any stage.
    '''
    # only the normalized split fractions are fixed: the normalization constraints then fix the flows
    # (fixing the flows as well leaves constraints without free variables -> IPOPT: too few degrees of freedom)
    n = pm['nst']
    fwd_norm = model.LambdaNorm if product == 'retentate' else model.PiNorm
    rec_norm = model.PiNorm if product == 'retentate' else model.LambdaNorm
    for i in range(n):
        for j in range(n):
            if j == i + 1:
                fwd_norm[i, j].fix(1.0)
            else:
                fwd_norm[i, j].fix(0.0)
            if j != i - 1:
                rec_norm[i, j].fix(0.0)
        model.fNorm[i].fix(1.0 if i == 0 else 0.0)
    return model


def structured_init(n, product, net_dp_frac, dil_total_norm, p_feed_bar, recycle=0.0):
    '''Series cascade in the TEA spirit (product stream sent to the next stage, dilution spread over stages 2..n).'''
    Lam, Pi = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n - 1):
        if product == 'retentate':
            Lam[i, i + 1] = 1.0
            Pi[i + 1, i] = recycle  # recycle of the other stream to the previous stage
        else:
            Pi[i, i + 1] = 1.0
            Lam[i + 1, i] = recycle
    f = np.zeros(n)
    f[0] = 1.0
    d = np.zeros(n)
    if n > 1 and dil_total_norm > 0:
        d[1:] = dil_total_norm / (n - 1)
    pp = p_feed_bar * (1 - net_dp_frac)
    return {
        'p_feed': p_feed_bar * 1e5,
        'pp_list': [pp * 1e5] * n,
        'LambdaNorm_mx': Lam,
        'PiNorm_mx': Pi,
        'dNorm_vector': d,
        'fNorm_vector': f,
    }


def random_init(n, p_feed_max_bar, rng, allow_dilution):
    '''Same sampling as optimization.opti_initialize.random_initialization.'''
    def random_upper_triangular(n, max_row_sum=0.9):
        A = np.zeros((n, n))
        for i in range(n):
            k = n - 1 - i
            if k > 0:
                vals = rng.random(k)
                s = np.sum(vals)
                if s > 0:
                    vals = vals * (rng.random() * max_row_sum) / s
                A[i, i + 1:] = vals
        return A
    p_feed = rng.uniform(0.8 * p_feed_max_bar, p_feed_max_bar)
    return {
        'p_feed': p_feed * 1e5,
        'pp_list': list(rng.uniform(0.8 * p_feed, p_feed, size=n) * 1e5),
        'LambdaNorm_mx': random_upper_triangular(n),
        'PiNorm_mx': random_upper_triangular(n),
        'dNorm_vector': rng.uniform(0, 0.5 / n, size=n) if allow_dilution else np.zeros(n),
        'fNorm_vector': np.ones(n) / n,
    }


def restricted_random_init(n, product, p_feed_max_bar, rng, allow_dilution):
    '''Random start of the simple recycle cascade (random recycle fractions, pressures, dilution).'''
    pp = structured_init(n, product, rng.uniform(0.05, 0.5), 0.0, p_feed_max_bar, recycle=0.0)
    other = pp['PiNorm_mx'] if product == 'retentate' else pp['LambdaNorm_mx']
    for i in range(1, n):
        other[i, i - 1] = rng.uniform(0, 0.9)
    pp['p_feed'] = rng.uniform(0.8, 1.0) * p_feed_max_bar * 1e5
    pp['pp_list'] = list(rng.uniform(0.5, 0.95, size=n) * pp['p_feed'])
    pp['dNorm_vector'] = rng.uniform(0, 1.0 / n, size=n) if allow_dilution else np.zeros(n)
    return pp


def try_initialize(constraints, objective, pm, pm_sim, process_parameters, product, sf_target, no_dilution,
                   restricted=False):
    '''Builds a fresh model and initializes it by simulation. Returns model or None.'''
    import optimization.opti_model
    import optimization.opti_initialize
    # NFSystem_model has no permeate molar power objective: built with the retentate one, replaced in adjust_model
    base_objective = 'retentate_molar_power' if objective == 'permeate_molar_power' else objective
    model = optimization.opti_model.NFSystem_model(constraints, base_objective, pm)
    if model is None:
        raise ValueError(f'NFSystem_model could not be built (objective {objective!r})')
    model = adjust_model(model, pm, product, sf_target, no_dilution)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            model, status = optimization.opti_initialize.nf_initialization(model, process_parameters, pm_sim)
    except (RuntimeWarning, ValueError, FloatingPointError, ZeroDivisionError, IndexError, TypeError):
        return None
    if status:
        return None
    if restricted:
        model = restrict_superstructure(model, pm, product)
    return model


def solve_ipopt(model, args, deadline=None):
    '''deadline (absolute time.time()): the solver never runs past it (--record-time-budget).'''
    from pyomo.opt import SolverFactory, SolverStatus, TerminationCondition
    max_cpu_time = args.ipopt_max_cpu_time
    if deadline is not None:
        remaining = deadline - time.time()
        if remaining <= 0:
            return False
        max_cpu_time = min(max_cpu_time, max(remaining, 1.0))
    solver = SolverFactory('ipopt')
    solver.options['max_iter'] = args.ipopt_max_iter
    solver.options['max_cpu_time'] = max_cpu_time
    try:
        results = solver.solve(model, tee=args.tee)
    except (ValueError, RuntimeError):
        return False
    return (results.solver.status == SolverStatus.ok and
            results.solver.termination_condition in (TerminationCondition.optimal, TerminationCondition.locallyOptimal))


def extract_solution(model, pm, product):
    '''
    Performance metrics of an optimized design (main solute = index 0), converted to SI:
    flows m3/s, pressures Pa, power W, energies J/mol, solvent consumption m3/mol.
    '''
    from pyomo.environ import value
    n = pm['nst']
    if product == 'retentate':
        F_prod_h = value(model.retentate_flow_rate)
        c_prod = [value(model.retentate_concentration[s]) for s in range(pm['ns'])]
        recovery = value(model.retentate_recovery[0])
        sf = value(model.retentate_separation_factor[0, 1]) if pm['ns'] > 1 else float('nan')
    else:
        F_prod_h = value(model.permeate_flow_rate)
        c_prod = [value(model.permeate_concentration[s]) for s in range(pm['ns'])]
        recovery = value(model.permeate_recovery[0])
        sf = value(model.permeate_separation_factor[0, 1]) if pm['ns'] > 1 else float('nan')

    power_W = value(model.power) * BAR / H  # bar m3/h -> W
    mol_flow = F_prod_h * c_prod[0] / H     # mol/s
    molar_energy = power_W / mol_flow if mol_flow > 0 else float('inf')  # J/mol
    dilution = sum(value(model.d[i]) for i in range(n)) / H  # m3/s
    active = [value(model.stages[i].F0) > 1e-4 * pm['F_feed'] for i in range(n)]
    n_active = int(sum(active))

    def mx(var):  # full precision: designs are re-simulated from the stored values (rounding breaks recycle balances)
        return str([[float(value(var[i, j])) for j in range(n)] for i in range(n)])

    pp_Pa = [value(model.stages[i].pp) * BAR for i in range(n)]
    return {
        'energy': molar_energy,
        'recovery': recovery,
        'separation_factor': sf,
        'F_product': F_prod_h / H,
        'c_product': c_prod,
        'power': power_W,
        'p_feed': value(model.p_feed) * BAR,
        'pp_list': str([float(p) for p in pp_Pa]),
        'dilution_flow': dilution,
        'n_stages_active': n_active,
        'total_area': n_active * pm['ne'] * pm['A'],
        'solvent_consumption': dilution / mol_flow if mol_flow > 0 else float('inf'),  # m3/mol
        'LambdaNorm': mx(model.LambdaNorm),
        'PiNorm': mx(model.PiNorm),
        'dNorm': str([float(value(model.dNorm[i])) for i in range(n)]),
        'fNorm': str([float(value(model.fNorm[i])) for i in range(n)]),
        'process_parameters': {  # simulation units (Pa)
            'p_feed': value(model.p_feed) * BAR,
            'pp_list': np.array(pp_Pa),
            'LambdaNorm_mx': np.array([[value(model.LambdaNorm[i, j]) for j in range(n)] for i in range(n)]),
            'PiNorm_mx': np.array([[value(model.PiNorm[i, j]) for j in range(n)] for i in range(n)]),
            'dNorm_vector': np.array([value(model.dNorm[i]) for i in range(n)]),
            'fNorm_vector': np.array([value(model.fNorm[i]) for i in range(n)]),
        },
    }


def validate_by_simulation(pm_sim, sol, product):
    '''Re-simulates the optimized design with the sequential-modular simulator. Returns (J/mol, SF, valid).'''
    import optimization.nf_simulation
    pp = {k: (np.where(np.abs(v) < 1e-6, 0.0, np.clip(v, 0, None)) if isinstance(v, np.ndarray) else v)
          for k, v in sol['process_parameters'].items()}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nf = optimization.nf_simulation.NFSystem(pm_sim, pp)
            nf.simulate(epsilon=1.0)
            desc, _ = nf.compute_descriptors()
    except Exception:
        return float('nan'), float('nan'), 0.0
    if product == 'retentate':
        mol_flow = desc['retentate_flow_rate'] * desc['c_retentate'][0]
        sf = desc['retentate_separation_factor'][0, 1] if pm_sim['ns'] > 1 else float('nan')
    else:
        mol_flow = desc['permeate_flow_rate'] * desc['c_permeate'][0]
        sf = desc['permeate_separation_factor'][0, 1] if pm_sim['ns'] > 1 else float('nan')
    energy = desc['total_power'] / mol_flow if mol_flow > 0 else float('inf')  # (Pa m3/h)/(mol/h) = J/mol
    return energy, sf, 1.0


def optimize_design(pm_builder, constraints, objective, product, sf_target, no_dilution, args, rng, deadline=None):
    '''
    Multistart optimization: structured (series cascade) initializations first, then random ones.
    Returns (best solution dict or None, pm_sim, n_feasible_inits, n_optimal).
    deadline (absolute time.time(), None: unlimited): no further start is begun past it and the running
    solve is capped at the time left, so the best solution found so far is kept rather than discarded.
    '''
    pm, pm_sim = pm_builder()
    n = pm['nst']
    p_max = pm['dp_max']
    restricted = restricted_superstructure(n, args)

    inits = []
    dil = 0.0 if no_dilution else 1.0
    for net_dp_frac in (0.5, 0.25, 0.1, 0.05):
        inits.append(structured_init(n, product, net_dp_frac, dil, p_max))
        if dil > 0:
            inits.append(structured_init(n, product, net_dp_frac, 0.5 * dil, p_max))

    best, n_feasible, n_optimal = None, 0, 0
    structured_done = False
    random_attempts = 0
    max_random_attempts = args.n_starts * args.init_attempts

    while n_feasible < args.n_starts:
        if deadline is not None and time.time() >= deadline:
            break  # out of record budget: return the best start found so far
        if inits and not structured_done:
            pp = inits.pop(0)
            if not inits:
                structured_done = True
        else:
            if random_attempts >= max_random_attempts:
                break
            random_attempts += 1
            pp = (restricted_random_init(n, product, p_max, rng, not no_dilution) if restricted
                  else random_init(n, p_max, rng, not no_dilution))

        pm, pm_sim = pm_builder()
        model = try_initialize(constraints, objective, pm, pm_sim, pp, product, sf_target, no_dilution, restricted)
        if model is None:
            continue
        n_feasible += 1
        structured_done = True  # one structured start is enough; the rest random

        if not solve_ipopt(model, args, deadline):
            continue
        sol = extract_solution(model, pm, product)
        if sf_target and not (sol['separation_factor'] >= sf_target * (1 - 1e-3)):
            continue
        n_optimal += 1
        if best is None or sol['energy'] < best['energy']:
            best = sol

    return best, pm_sim, n_feasible, n_optimal


# ---------------------------------------------------------------------------------------------
# Record-level workflow
# ---------------------------------------------------------------------------------------------

OPT_NUMERIC_COLUMNS = [
    'opt_nf_ternary_energy', 'opt_nf_ternary_recovery', 'opt_nf_ternary_separation_factor',
    'opt_nf_ternary_total_area', 'opt_nf_ternary_n_stages_active', 'opt_nf_coupled_energy',
    'opt_nf_coupled_recovery', 'opt_nf_coupled_total_area', 'opt_nf_coupled_no_stages',
    'opt_nf_coupled_ternary_energy', 'opt_nf_coupled_nf_energy', 'opt_nf_coupled_evap_energy',
    'opt_tnf_solvent_consumption', 'opt_nf_coupled_solvent_consumption', 'opt_nf_energy_reduction',
    'opt_nf_coupled_production_rate', 'opt_nf_coupled_specific_area', 'opt_nf_coupled_binary_utilization']


def _nan_opt_columns(record):
    for k in OPT_NUMERIC_COLUMNS:
        record.setdefault(k, float('nan'))


def copy_tea_into_opt(record, row, nf_config, c_feed):
    '''TEA NF route copied into the opt_ columns (used when optimization is skipped by the stage cap).'''
    rec_conc = row['nf_coupled_recovery'] / row['nf_evap_recovery'] if row['nf_evap_recovery'] > 0 else float('nan')
    record['opt_nf_ternary_energy'] = row['nf_ternary_energy']
    record['opt_nf_ternary_recovery'] = row['nf_evap_recovery']
    record['opt_nf_ternary_total_area'] = row['nf_evap_total_area']
    record['opt_nf_ternary_n_stages_active'] = row['nf_evap_no_stages']
    record['opt_nf_coupled_energy'] = row['nf_coupled_energy']
    record['opt_nf_coupled_ternary_energy'] = row['nf_coupled_ternary_energy']
    record['opt_nf_coupled_nf_energy'] = row['nf_coupled_nf_energy']
    record['opt_nf_coupled_evap_energy'] = row['nf_coupled_evap_energy']
    record['opt_nf_coupled_recovery'] = row['nf_coupled_recovery']
    record['opt_nf_coupled_total_area'] = row['nf_coupled_total_area']
    record['opt_nf_coupled_no_stages'] = row['nf_coupled_no_stages']
    record['opt_tnf_solvent_consumption'] = row.get('tnf_solvent_consumption', float('nan'))
    record['opt_nf_coupled_solvent_consumption'] = row.get('tnf_solvent_consumption', float('nan')) / rec_conc if rec_conc > 0 else float('inf')
    record['opt_conc_route'] = {'nanofiltration-none': 'none', 'nanofiltration-evaporation': 'evaporation',
                                'nanofiltration-nanofiltration': 'nanofiltration',
                                'nanofiltration-coupled': 'coupled'}.get(nf_config, 'none')
    record['opt_nf_coupled_production_rate'] = row['nf_coupled_production_rate']
    record['opt_nf_coupled_specific_area'] = row['nf_coupled_specific_area']
    record['opt_nf_coupled_binary_utilization'] = row['nf_coupled_binary_utilization']
    record['opt_nf_energy_reduction'] = reduction_calculation(row['ext_evap_energy'], row['nf_coupled_energy'])
    sustainability_reductions(record, 'opt_nf_', row['ext_evap_energy'], row['nf_coupled_nf_energy'],
                              row['nf_coupled_evap_energy'], row['nf_coupled_specific_area'])


def optimize_record(idx, row, args):
    t_start = time.time()
    row = row.copy()
    record = row.to_dict()
    rng = np.random.default_rng(args.seed + int(idx))

    # Soft wall-clock budget: no new multistart / concentration level is begun past the deadline and the
    # running IPOPT solve is capped at the time left. Whatever optimum was already found is kept, so the
    # budget costs refinement (extra starts, extra concentration levels), not the record itself.
    budget = getattr(args, 'record_time_budget', 0) or 0
    deadline = t_start + budget if budget > 0 else None
    over_budget = (lambda: deadline is not None and time.time() >= deadline)
    record['opt_time_budget_s'] = budget
    record['opt_time_budget_hit'] = False

    cratio_0, cratio_target = args.cratio_0, args.cratio_target
    sf_target = cratio_target / cratio_0
    solvent = row['solvent']
    c_feed = tea_feed_concentrations(row, cratio_0)
    F_feed = tea_feed_flow(row['permeance'])  # m3/s
    # TNF feed as in the TEA (halved where the TEA hit the solubility check); target: original feed
    feed_scale = tea_feed_scale(row, c_feed, F_feed)
    c_feed_tnf = [c * feed_scale for c in c_feed]
    product = 'retentate' if row['solute_rejection_1'] >= row['solute_rejection_2'] else 'permeate'
    nf_config = tea_nf_best_configuration(row)
    n_tnf_tea = row['nf_evap_no_stages']

    record['opt_separation_type'] = SEPARATION_TYPE
    record['opt_sd_model'] = args.sd_model
    record['tea_nf_best_configuration'] = nf_config
    record['opt_sf_target'] = sf_target
    record['opt_feed_flow'] = F_feed
    record['opt_feed_c_main'] = c_feed_tnf[0]      # TNF feed as used (TEA halving included)
    record['opt_feed_c_impurity'] = c_feed_tnf[1]
    record['opt_conc_target'] = c_feed[0]           # concentration target: original main-solute feed
    record['opt_tnf_product_stream'] = product
    record['opt_feed_scale'] = feed_scale

    # solute permeances of the optimization model, inferred at the rejection pressure
    for i in (1, 2):
        L = infer_solute_permeance(row['solute_rejection_%d' % i], row['solute_molar_volume_%d' % i],
                                   row['permeance'], args.rejection_pressure, args.rejection_temperature, args.sd_model)
        row['_opt_L_%d' % i] = L
        record['opt_solute_permeance_%d' % i] = L

    # concentration membrane: the one the TEA used (binary membrane -> its own main-solute permeance)
    conc_membrane = 'binary' if row.get('concentration_membrane_source') == 'binary' else 'ternary'
    conc_rejection_1 = row['solute_rejection_1']
    if conc_membrane == 'binary':
        row['_opt_L_binary_1'] = infer_solute_permeance(
            row['solute_rejection_binary_1'], row['solute_molar_volume_1'], row['permeance_binary'],
            args.rejection_pressure, args.rejection_temperature, args.sd_model)
        record['opt_solute_permeance_binary_1'] = row['_opt_L_binary_1']
        conc_rejection_1 = row['solute_rejection_binary_1']
        if not _finite(row['_opt_L_binary_1']):
            conc_membrane, conc_rejection_1 = 'ternary', row['solute_rejection_1']  # not representable
    record['opt_conc_membrane'] = conc_membrane

    # allowed stages
    n_tnf = int(n_tnf_tea) + 1 if _finite(n_tnf_tea) else 0
    n_conc_tea = tea_concentration_stages(row, nf_config)
    tea_used_conc_nf = nf_config in ('nanofiltration-nanofiltration', 'nanofiltration-coupled')
    if n_conc_tea <= 0:
        n_conc_tea = int(row['nf_nf_no_stages'] - n_tnf_tea) if (_finite(row['nf_nf_no_stages']) and _finite(n_tnf_tea)) else 1
    n_conc = max(n_conc_tea, 1) + 1
    record['opt_tnf_n_stages_allowed'] = n_tnf
    record['opt_conc_n_stages_allowed'] = n_conc

    tnf_feasible = _finite(row['nf_ternary_energy']) and _finite(n_tnf_tea)
    if not tnf_feasible:
        record['opt_status'] = 'tnf_infeasible'
    elif int(n_tnf_tea) == 0:
        record['opt_status'] = 'tnf_not_needed'
    elif n_tnf > args.max_opt_stages or (tea_used_conc_nf and args.conc_mode != 'never' and n_conc > args.max_opt_stages):
        record['opt_status'] = 'tea_copied_stage_cap'
    elif not (_finite(row['_opt_L_1']) and _finite(row['_opt_L_2'])):
        record['opt_status'] = 'solute_permeance_not_representable'
    else:
        record['opt_status'] = 'pending'

    if record['opt_status'] == 'tea_copied_stage_cap':
        copy_tea_into_opt(record, row, nf_config, c_feed)
    if record['opt_status'] != 'pending':
        _nan_opt_columns(record)
        record['opt_time_s'] = time.time() - t_start
        return finalize_comparison(record, row), ('Sample', idx, record['opt_status'])

    # concentration stages beyond the cap are only possible where the TEA route had no NF concentration
    n_conc = min(n_conc, args.max_opt_stages)
    record['opt_conc_n_stages_allowed'] = n_conc

    # ---- 1. Ternary NF optimization
    if product == 'retentate':
        constraints, objective = {'retentate_separation_factor': sf_target}, 'retentate_molar_power'
    else:
        constraints, objective = {'permeate_separation_factor': sf_target}, 'permeate_molar_power'

    # total dilution limit: --dilution-cap-factor x the dilution of the TEA cascade (at the TEA stage number)
    F_dil_tea = tea_tnf_dilution(n_tnf_tea, F_feed, product)
    F_dil_max = args.dilution_cap_factor * F_dil_tea
    tnf_no_dilution = not F_dil_max > 0
    record['opt_tnf_tea_dilution'] = F_dil_tea
    record['opt_tnf_dilution_cap'] = F_dil_max
    # recovery lower bounds relative to the TEA (excludes degenerate zero-flow optima)
    tnf_recovery_lb = args.min_recovery_ratio * row['nf_evap_recovery'] if _finite(row['nf_evap_recovery']) else 0.0
    tea_conc_rec = (row['nf_coupled_recovery'] / row['nf_evap_recovery']
                    if tea_used_conc_nf and row['nf_evap_recovery'] > 0 else 1.0)
    conc_recovery_lb = args.min_recovery_ratio * min(tea_conc_rec, 1.0)
    record['opt_tnf_recovery_lb'] = tnf_recovery_lb
    record['opt_conc_recovery_lb'] = conc_recovery_lb

    def tnf_pm():  # F_dil_feed > 0 keeps the dilution normalization defined; d is fixed to 0 without dilution
        return build_pm(row, [0, 1], c_feed_tnf, F_feed * H, (F_dil_max if not tnf_no_dilution else 1e-6 * F_feed) * H,
                        n_tnf, product, args, recovery_lb=tnf_recovery_lb)

    tnf, tnf_pm_sim, n_feas, n_opt = optimize_design(tnf_pm, constraints, objective, product, sf_target,
                                                     tnf_no_dilution, args, rng, deadline)
    record['opt_tnf_feasible_inits'] = n_feas
    record['opt_tnf_optimal_starts'] = n_opt
    record['opt_time_budget_hit'] = over_budget()

    if tnf is None:
        record['opt_status'] = ('tnf_time_budget' if over_budget()
                                else ('tnf_no_init' if n_feas == 0 else 'tnf_not_converged'))
        _nan_opt_columns(record)
        record['opt_time_s'] = time.time() - t_start
        return finalize_comparison(record, row), ('Sample', idx, record['opt_status'])

    for k in ['energy', 'recovery', 'separation_factor', 'F_product', 'power', 'p_feed', 'pp_list', 'dilution_flow',
              'n_stages_active', 'total_area', 'LambdaNorm', 'PiNorm', 'dNorm', 'fNorm']:
        record['opt_nf_ternary_' + k] = tnf[k]
    record['opt_nf_ternary_c_main'] = tnf['c_product'][0]
    record['opt_nf_ternary_c_impurity'] = tnf['c_product'][1]
    record['opt_tnf_solvent_consumption'] = tnf['solvent_consumption']

    if args.validate:
        e_sim, sf_sim, ok = validate_by_simulation(tnf_pm_sim, tnf, product)
        record['opt_nf_ternary_sim_energy'] = e_sim
        record['opt_nf_ternary_sim_separation_factor'] = sf_sim
        record['opt_nf_ternary_sim_valid'] = ok

    E_tnf, rec_tnf = tnf['energy'], tnf['recovery']
    c_in, F_in = tnf['c_product'][0], tnf['F_product']  # mol/m3, m3/s
    c_target = c_feed[0]  # TEA: target_is_max=False -> back to the main-solute feed concentration

    # ---- 2. Concentration after TNF
    E_ev0 = evaporation_energy(c_in, c_target, solvent)
    best_conc = {
        'route': 'none' if c_in >= c_target else 'evaporation',
        'E_total': E_tnf + E_ev0, 'E_ternary': E_tnf, 'E_nf': 0.0, 'E_evap': E_ev0,
        'recovery': 1.0, 'area': 0.0, 'n_stages': 0, 'c_shift': c_in,
    }

    run_conc_nf = (args.conc_mode == 'always' or (args.conc_mode == 'tea' and tea_used_conc_nf))
    run_conc_nf = run_conc_nf and c_in < c_target and conc_rejection_1 > 0 and F_in > 0
    record['opt_conc_nf_optimized'] = bool(run_conc_nf)

    if run_conc_nf:
        ks = range(1, args.conc_levels + 1)
        if args.conc_grid == 'log':  # as the TEA coupled search (concentration_grid)
            levels = [c_in * (c_target / c_in) ** (k / args.conc_levels) for k in ks]
        else:
            levels = [c_in + (c_target - c_in) * k / args.conc_levels for k in ks]
        n_conc_opt = 0
        for c_lvl in levels:
            if over_budget():
                break  # keep the best concentration route found so far (evaporation is always available)
            def conc_pm():
                return build_pm(row, [0], [c_in], F_in * H, 0.0, n_conc, 'retentate', args, membrane=conc_membrane,
                                recovery_lb=conc_recovery_lb)
            sol, _, _, n_opt_c = optimize_design(conc_pm, {'retentate_concentration': c_lvl}, 'retentate_molar_power',
                                                 'retentate', None, True, args, rng, deadline)
            if sol is None or sol['recovery'] <= 0:
                continue
            n_conc_opt += n_opt_c
            c_out = sol['c_product'][0]
            E_ev = evaporation_energy(c_out, c_target, solvent)
            E_tot = E_tnf / sol['recovery'] + sol['energy'] + E_ev
            if E_tot < best_conc['E_total']:
                best_conc = {
                    'route': 'nanofiltration' if E_ev == 0 else 'coupled',
                    'E_total': E_tot, 'E_ternary': E_tnf / sol['recovery'], 'E_nf': sol['energy'], 'E_evap': E_ev,
                    'recovery': sol['recovery'], 'area': sol['total_area'], 'n_stages': sol['n_stages_active'],
                    'c_shift': c_out, 'pp_list': sol['pp_list'], 'p_feed': sol['p_feed'],
                    'LambdaNorm': sol['LambdaNorm'], 'PiNorm': sol['PiNorm'], 'fNorm': sol['fNorm'],
                }
        record['opt_conc_optimal_runs'] = n_conc_opt

    record['opt_conc_route'] = best_conc['route']
    record['opt_conc_nf_energy'] = best_conc['E_nf']
    record['opt_conc_evap_energy'] = best_conc['E_evap']
    record['opt_conc_nf_recovery'] = best_conc['recovery']
    record['opt_conc_nf_total_area'] = best_conc['area']
    record['opt_conc_nf_n_stages_active'] = best_conc['n_stages']
    record['opt_conc_shift_concentration'] = best_conc['c_shift']
    for k in ['p_feed', 'pp_list', 'LambdaNorm', 'PiNorm', 'fNorm']:
        record['opt_conc_nf_' + k] = best_conc.get(k, '')

    # ---- 3. Metrics of the optimized NF route (TEA naming with opt_ prefix)
    record['opt_nf_ternary_energy'] = E_tnf
    record['opt_nf_coupled_energy'] = best_conc['E_total']
    record['opt_nf_coupled_ternary_energy'] = best_conc['E_ternary']
    record['opt_nf_coupled_nf_energy'] = best_conc['E_ternary'] + best_conc['E_nf']  # electricity
    record['opt_nf_coupled_evap_energy'] = best_conc['E_evap']                      # heat
    record['opt_nf_coupled_recovery'] = rec_tnf * best_conc['recovery']
    record['opt_nf_coupled_total_area'] = tnf['total_area'] + best_conc['area']
    record['opt_nf_coupled_no_stages'] = tnf['n_stages_active'] + best_conc['n_stages']
    record['opt_nf_ternary_total_area'] = tnf['total_area']
    record['opt_nf_ternary_n_stages_active'] = tnf['n_stages_active']
    # dilution solvent per mol of final product (concentration losses included)
    record['opt_nf_coupled_solvent_consumption'] = tnf['solvent_consumption'] / best_conc['recovery']
    # production rate: TNF product rate x concentration recovery (the optimized concentration step is
    # designed for the TNF product flow, so ternary and binary steps both run non-stop)
    tnf_rate = tnf['F_product'] * tnf['c_product'][0] * 3600  # mol/h
    rate = tnf_rate * best_conc['recovery']
    record['opt_nf_coupled_production_rate'] = rate
    record['opt_nf_coupled_specific_area'] = (record['opt_nf_coupled_total_area'] / rate if rate > 0
                                              else (0.0 if record['opt_nf_coupled_total_area'] == 0 else float('inf')))
    record['opt_nf_coupled_binary_utilization'] = 1.0 if best_conc['area'] > 0 else float('nan')
    record['opt_nf_energy_reduction'] = reduction_calculation(row['ext_evap_energy'], best_conc['E_total'])
    sustainability_reductions(record, 'opt_nf_', row['ext_evap_energy'], record['opt_nf_coupled_nf_energy'],
                              record['opt_nf_coupled_evap_energy'], record['opt_nf_coupled_specific_area'])
    record['opt_status'] = 'optimal'
    record['opt_time_s'] = time.time() - t_start
    record['opt_time_budget_hit'] = record['opt_time_budget_hit'] or over_budget()

    message = ('Sample', idx, 'TNF E (J/mol) TEA/opt:', round(row['nf_ternary_energy'], 1), '/', round(E_tnf, 1),
               '| NF route TEA/opt:', round(row['nf_coupled_energy'], 1), '/', round(best_conc['E_total'], 1),
               '| conc:', best_conc['route'], '| %.0f s' % record['opt_time_s'],
               '| budget hit' if record['opt_time_budget_hit'] else '')
    return finalize_comparison(record, row), message


def finalize_comparison(record, row):
    '''Comparison columns: best NF route (TEA vs optimized) vs best extraction route (TEA).'''
    tea_nf = row['nf_coupled_energy'] if _finite(row['nf_coupled_energy']) else float('inf')
    opt_nf = record.get('opt_nf_coupled_energy', float('nan'))
    opt_nf = opt_nf if _finite(opt_nf) else float('inf')
    ext = row['ext_coupled_energy'] if _finite(row['ext_coupled_energy']) else float('inf')

    record['cmp_tea_nf_energy'] = tea_nf
    record['cmp_opt_nf_energy'] = opt_nf
    record['cmp_ext_energy'] = ext
    record['cmp_best_nf_energy'] = min(tea_nf, opt_nf)
    record['cmp_best_nf_source'] = 'none' if np.isinf(min(tea_nf, opt_nf)) else ('optimized' if opt_nf < tea_nf else 'tea')
    record['cmp_opt_nf_vs_tea_nf_reduction'] = reduction_calculation(tea_nf, opt_nf) if np.isfinite(opt_nf) else float('nan')

    # best ternary technology with the optimized NF energy (TEA NF energy where no opt result exists)
    nf_from_opt = np.isfinite(opt_nf)
    nf_for_cmp = opt_nf if nf_from_opt else tea_nf
    if np.isinf(nf_for_cmp) and np.isinf(ext):
        best, lowest = 'none', float('inf')
    elif nf_for_cmp < ext:
        best, lowest = 'nanofiltration', nf_for_cmp
    else:
        best, lowest = 'extraction', ext
    record['opt_best_ternary'] = best
    record['opt_lowest_energy'] = lowest
    record['opt_energy_reduction'] = reduction_calculation(row['ext_evap_energy'], lowest) if best != 'none' else 0.0
    record['opt_best_technology_changed'] = best != row['best_ternary']

    if best == 'nanofiltration':
        rec = record['opt_nf_coupled_recovery'] if nf_from_opt else row['nf_coupled_recovery']
        sc = record['opt_tnf_solvent_consumption'] if nf_from_opt else row.get('tnf_solvent_consumption', float('nan'))
    elif best == 'extraction':
        rec, sc = row['ext_coupled_recovery'], row.get('ext_solvent_consumption', float('nan'))
    else:
        rec, sc = 0.0, float('inf')
    record['opt_recovery_for_best'] = rec
    record['opt_solvent_consumption_for_best'] = sc  # m3/mol of ternary product (TEA basis)
    return record


def _optimize_record_star(task):
    idx, row, args = task
    try:
        if args.tee:
            return optimize_record(idx, row, args)
        with open(os.devnull, 'w') as devnull, contextlib.redirect_stdout(devnull):
            return optimize_record(idx, row, args)
    except Exception as e:
        record = row.to_dict()
        record['opt_status'] = 'error: ' + repr(e)[:200]
        record['opt_traceback'] = traceback.format_exc()[-1000:]
        _nan_opt_columns(record)
        try:
            record = finalize_comparison(record, row)
        except Exception:
            pass
        return record, ('Sample', idx, 'ERROR', repr(e)[:200])


# ---------------------------------------------------------------------------------------------
# Sample selection and run
# ---------------------------------------------------------------------------------------------

# Default screening sample (all of it can be changed on the command line):
#   SAMPLE_PAIRS          dataset pairs (--pairs dset1:dset2 ..., or the positional <dset1> <dset2>)
#   SAMPLE_SOLVENTS       solvents (--solvents); each solvent is sampled independently
#   SAMPLE_CRATIO_0/_TARGET  concentration ratios of the TEA results (--cratio-0, --cratio-target)
#   SAMPLE_SIZE           product-impurity pairs per dataset pair (--n-samples; 0: every eligible pair)
#   SAMPLE_CRITERION      eligible record: 'feasible' (ternary NF feasible in the TEA) or 'best' (also
#                         best_ternary == 'nanofiltration') (--sample-criterion)
#   SAMPLE_PAIR_FEASIBILITY  'any': SAMPLE_CRITERION met for at least one of the parameter
#                         samples of the pair; 'all': for all of them (--pair-feasibility)
#   SAMPLE_SEED           seed of the random selection (--sample-seed)
# A product-impurity pair is identified by pair_idx; all its parameter samples (sample_idx, 5 per pair)
# are screened (those with infeasible ternary NF are kept with opt_status 'tnf_infeasible'). Each solvent is
# sampled on its own (different pairs per solvent); the selected pair_idx are written next to the output as
# <out-dir>/<pair>_<solvent>_<ratio>[_best]_samples.csv.
SAMPLE_PAIRS = [('fda', 'retro'), ('fda', 'fda_i'), ('fda', 'genotoxic'), ('uspto_p', 'uspto_i')]
SAMPLE_SOLVENTS = ['Acetonitrile', 'Toluene', 'Methanol']
SAMPLE_CRATIO_0 = 10
SAMPLE_CRATIO_TARGET = 100
SAMPLE_SIZE = 50
SAMPLE_CRITERION = 'feasible'  # 'feasible': ternary NF feasible in the TEA; 'best': NF is also the best ternary process
SAMPLE_PAIR_FEASIBILITY = 'any'
SAMPLE_SEED = 0
SAMPLE_KEY = ['pair_idx']

# Run-time limits (measured on the 1500-record Acetonitrile screening of 2025-11-22/24, 444 CPU-h in total):
#   57 % of the CPU time went to 281 'tnf_not_converged' records that ran 3 full IPOPT solves each, nearly all
#   of them against the old 1800 s solver cap, and returned nothing. Successful records are far cheaper
#   (median 694 s for the whole record, i.e. all of its up to 12 solves), so a 600 s cap per solve cuts the
#   wasted time roughly threefold while leaving converging solves plenty of room.
IPOPT_MAX_CPU_TIME = 600      # s per IPOPT solve (--ipopt-max-cpu-time)
RECORD_TIME_BUDGET = 5400     # s per record, soft (--record-time-budget); 0: unlimited


def tnf_feasible_mask(df):
    '''Ternary NF feasible in the TEA, for records with valid inputs (tea_status 'ok', if the column exists).'''
    n = pd.to_numeric(df['nf_evap_no_stages'], errors='coerce')
    mask = np.isfinite(pd.to_numeric(df['nf_ternary_energy'], errors='coerce')) & np.isfinite(n) & (n >= 1)
    if 'tea_status' in df:
        mask &= df['tea_status'] == 'ok'
    return mask


def sample_eligible_mask(df, criterion='feasible'):
    '''Records eligible for sampling. feasible: ternary NF feasible in the TEA; best: and NF is the best ternary process.'''
    mask = tnf_feasible_mask(df)
    if criterion == 'best':
        mask &= df['best_ternary'] == 'nanofiltration'
    return mask


def select_samples(df, n_samples, seed, key, feasibility='any', criterion='feasible'):
    '''
    df: TEA results of one dataset pair in one solvent. Returns the selected product-impurity pairs (DataFrame of
    SAMPLE_KEY): pairs whose records meet the criterion (sample_eligible_mask) for any / all of their parameter
    samples, n_samples of them drawn at random (all if n_samples <= 0 or fewer are available).
    key (dset1, dset2, solvent) seeds the draw, so each solvent is sampled independently and reproducibly.
    '''
    eligible = sample_eligible_mask(df, criterion).groupby(df['pair_idx'])
    ok = eligible.any() if feasibility == 'any' else eligible.all()
    candidates = sorted(ok.index[ok.to_numpy()].tolist())
    if 0 < n_samples < len(candidates):
        rng = np.random.default_rng([seed, zlib.crc32('_'.join(key).encode())])
        candidates = [candidates[i] for i in sorted(rng.choice(len(candidates), n_samples, replace=False))]
    elif n_samples > len(candidates):
        print(f'{key}: only {len(candidates)} eligible product-impurity pairs (requested {n_samples})')
    return pd.DataFrame({'pair_idx': candidates})


# Partial results: every output file is written incrementally to <name>_opti.partial.csv while the pool runs,
# so an interrupted run (SLURM time limit) keeps its finished records and the next run resumes from them.
# The final <name>_opti.csv is only written once every record of that file is present; the partial is then removed.
PARTIAL_IDX_COLUMN = '_opti_row_index'


def partial_path(key):
    return (key[:-4] if key.endswith('.csv') else key) + '.partial.csv'


def load_partial(key):
    '''Finished records of an earlier interrupted run: {TEA row index: record}, {} if there are none.'''
    path = partial_path(key)
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print('Unreadable partial results, starting this file over:', path, repr(e), flush=True)
        return {}
    if PARTIAL_IDX_COLUMN not in df.columns or not len(df):
        return {}
    done = {}
    for rec in df.to_dict('records'):
        done[int(rec.pop(PARTIAL_IDX_COLUMN))] = rec
    return done


def write_partial(key, done):
    '''Atomically rewrite the partial file of one output (tmp + replace: never a half-written file).'''
    rows = [dict(rec, **{PARTIAL_IDX_COLUMN: idx}) for idx, rec in done.items()]
    path = partial_path(key)
    tmp = path + '.tmp'
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def _keyed_star(task):
    key, idx, row, args = task
    return key, idx, _optimize_record_star((idx, row, args))


def run_screening(args, ratio_tag):
    '''Selects the samples of every pair, optimizes all of them in one process pool, writes one file per pair and solvent.'''
    tasks, outputs, done = [], {}, {}
    crit_tag = '' if args.sample_criterion == 'feasible' else '_' + args.sample_criterion  # keeps the two samplings apart
    for dset1, dset2 in args.pairs:
        for solvent in args.solvents:  # every solvent is sampled on its own
            name = '%s_%s_%s_%s%s_results' % (dset1, dset2, solvent, ratio_tag, args.tea_tags)
            input_path = os.path.join(args.tea_dir, name + '.csv')
            if not os.path.exists(input_path):
                print('TEA results missing, skipping:', input_path)
                continue
            df = pd.read_csv(input_path)
            missing = [c for c in REQUIRED_TEA_COLUMNS + SAMPLE_KEY + ['best_ternary'] * (args.sample_criterion == 'best')
                       if c not in df.columns]
            if missing:
                raise SystemExit(f'{input_path} lacks {missing}: regenerate it with the current appdata_tea.py')

            selection = select_samples(df, args.n_samples, args.sample_seed, (dset1, dset2, solvent),
                                       args.pair_feasibility, args.sample_criterion)
            selection.to_csv(os.path.join(args.out_dir, name + crit_tag + '_samples.csv'), index=False)
            chosen = df[df['pair_idx'].isin(selection['pair_idx'])]  # all parameter samples of the pairs; keeps row index
            if args.max_rows:
                chosen = chosen.iloc[:args.max_rows]
            print(f'{dset1}-{dset2} {solvent}: {len(selection)} product-impurity pairs, {len(chosen)} records', flush=True)
            key = os.path.join(args.out_dir, name + crit_tag + '_opti.csv')
            outputs[key] = list(chosen.index)

            # a partial file older than its TEA input belongs to superseded TEA results
            if args.resume and os.path.exists(partial_path(key)) and \
                    os.path.getmtime(partial_path(key)) < os.path.getmtime(input_path):
                print('  partial results predate the TEA file, discarding:', partial_path(key), flush=True)
                os.remove(partial_path(key))
            done[key] = load_partial(key) if args.resume else {}
            if done[key]:
                print(f'  resuming: {len(done[key])} of {len(chosen)} records already done', flush=True)
            tasks += [(key, idx, row, args) for idx, row in chosen.iterrows() if idx not in done[key]]

    print(f'{len(tasks)} records to screen with {args.n_processes} processes', flush=True)
    if args.n_processes <= 1:
        results = map(_keyed_star, tasks)
    else:
        import multiprocessing
        # maxtasksperchild limits memory growth of long-lived pyomo workers; unordered: better load balance
        pool = multiprocessing.Pool(args.n_processes, maxtasksperchild=args.max_tasks_per_child)
        results = pool.imap_unordered(_keyed_star, tasks, chunksize=1)

    t_pool, n_done, dirty, last_flush = time.time(), 0, set(), time.time()

    def flush():
        for k in dirty:
            write_partial(k, done[k])
        dirty.clear()

    try:
        for key, idx, (record, message) in results:
            done[key][idx] = record
            dirty.add(key)
            n_done += 1
            print(os.path.basename(key), *message, flush=True)
            if len(dirty) >= 1 and (n_done % args.flush_every == 0 or time.time() - last_flush >= args.flush_seconds):
                flush()
                last_flush = time.time()
                elapsed = time.time() - t_pool
                eta = elapsed / n_done * (len(tasks) - n_done)
                print(f'  [progress] {n_done}/{len(tasks)} records | {elapsed / 60:.0f} min elapsed '
                      f'| ETA {eta / 60:.0f} min', flush=True)
    finally:
        flush()  # also on SIGTERM / Ctrl-C: nothing finished is lost beyond the last few records
        if args.n_processes > 1:
            pool.terminate()
            pool.join()

    for key, idxs in outputs.items():
        have = done.get(key, {})
        missing = [i for i in idxs if i not in have]
        if missing:
            print(f'INCOMPLETE {key}: {len(idxs) - len(missing)}/{len(idxs)} records done, '
                  f'kept in {partial_path(key)} -- rerun the same command to resume', flush=True)
            continue
        out = pd.DataFrame([have[i] for i in idxs])
        out.to_csv(key, index=False)
        counts = out['opt_status'].value_counts().to_dict() if len(out) else {}
        print('Saved', key, '| status counts:', counts, flush=True)
        if os.path.exists(partial_path(key)):
            os.remove(partial_path(key))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Optimization screening of appdata TEA results (impurity removal only).')
    p.add_argument('positional', nargs='*',
                   help='optional: <dset1> <dset2> (one pair instead of the default sample pairs) and/or n_processes')
    p.add_argument('--pairs', nargs='+', default=None, metavar='DSET1:DSET2',
                   help='dataset pairs (default: %s)' % ' '.join(f'{a}:{b}' for a, b in SAMPLE_PAIRS))
    p.add_argument('--n-samples', type=int, default=SAMPLE_SIZE,
                   help='product-impurity pairs per dataset pair (0: all eligible); all their parameter samples are screened')
    p.add_argument('--sample-criterion', choices=['feasible', 'best'], default=SAMPLE_CRITERION,
                   help='eligible records: ternary NF feasible (TEA), or NF also the best ternary process (best_ternary)')
    p.add_argument('--pair-feasibility', choices=['any', 'all'], default=SAMPLE_PAIR_FEASIBILITY,
                   help='eligible pairs: records meet --sample-criterion for any / all parameter samples (per solvent)')
    p.add_argument('--sample-seed', type=int, default=SAMPLE_SEED)
    p.add_argument('--n-processes', type=int, default=1)
    p.add_argument('--cratio-0', type=float, default=SAMPLE_CRATIO_0)
    p.add_argument('--cratio-target', type=float, default=SAMPLE_CRATIO_TARGET)
    p.add_argument('--solvents', nargs='+', default=SAMPLE_SOLVENTS, help='solvents to screen (default: %(default)s)')
    p.add_argument('--tea-dir', default='results_appdata/tea/')
    p.add_argument('--out-dir', default='results_appdata/tea_opti/')
    p.add_argument('--sd-model', choices=['classical', 'simplified'], default='classical',
                   help='solution-diffusion variant of the optimization model (TEA uses classical)')
    p.add_argument('--rejection-pressure', type=float, default=30e5,
                   help='Pa, pressure at which the rejections were predicted (solute permeance inference)')
    p.add_argument('--rejection-temperature', type=float, default=TEA_T, help='K, temperature of the permeance inference')
    p.add_argument('--max-opt-stages', type=int, default=10,
                   help='records needing more stages (TEA + 1) are not optimized; the TEA result is copied')
    p.add_argument('--min-recovery-ratio', type=float, default=0.5,
                   help='product recovery >= ratio x TEA recovery (ternary step; concentration step: TEA NF '
                        'concentration recovery, 1 if the TEA used none); 0: off')
    p.add_argument('--full-superstructure-max-stages', type=int, default=3,
                   help='problems with more stages use the simple recycle cascade (product stream forwarded, '
                        'other stream partly recycled to the previous stage) instead of the full superstructure')
    p.add_argument('--n-starts', type=int, default=3, help='feasible initializations (multistart) per optimization')
    p.add_argument('--init-attempts', type=int, default=10, help='random initialization attempts per start')
    p.add_argument('--conc-mode', choices=['always', 'tea', 'never'], default='always',
                   help="optimize NF concentration after TNF: 'tea' only where the TEA NF route used NF concentration")
    p.add_argument('--conc-levels', type=int, default=3, help='NF exit concentrations tried in the coupled concentration step')
    p.add_argument('--conc-grid', choices=['log', 'linear'], default='log',
                   help='spacing of the NF exit concentrations (log: as the appdata TEA coupled search)')
    p.add_argument('--tea-tags', default='',
                   help="option tags of the TEA result file names (appdata_tea.py), e.g. '_contop'")
    p.add_argument('--dilution-cap-factor', type=float, default=2.0,
                   help='total TNF dilution limit = factor x the dilution of the TEA cascade at the TEA stage number '
                        '(retentate product: 0.75*(n-1) feed flows, permeate product: 0.25*(n-1); 0 for n = 1)')
    p.add_argument('--concentration-factor-cap', type=float, default=20.0,
                   help='upper bound of every concentration variable (also per element node) as a multiple of the highest '
                        'feed concentration (min. 50 mol/m3); 0: no cap (bulk concentrations only limited by the '
                        'solubility, --solubility-limit)')
    p.add_argument('--mass-concentration-max', type=float, default=0.0,
                   help='max. total solute mass concentration (g/L) of every bulk concentration (0: off)')
    p.add_argument('--stage-cut-max', type=float, default=0.85,
                   help='max. stage cut (permeate / feed flow) of every stage; also bounds every element cut')
    p.add_argument('--solubility-limit', type=float, default=0.95,
                   help='bulk concentrations <= this fraction of the solubility (TEA first-stage check: 0.95; 0: off)')
    p.add_argument('--no-pressure-exchange', dest='pressure_exchange', action='store_false',
                   help='disable the pressure exchanger of the optimization model (the TEA has none)')
    p.add_argument('--pex-eff', type=float, default=0.85)
    p.add_argument('--no-validate', dest='validate', action='store_false', help='skip re-simulation of the optimum')
    p.add_argument('--ipopt-max-iter', type=int, default=3000)
    p.add_argument('--ipopt-max-cpu-time', type=float, default=IPOPT_MAX_CPU_TIME,
                   help='s, per IPOPT solve (default: %(default)s)')
    p.add_argument('--record-time-budget', type=float, default=RECORD_TIME_BUDGET,
                   help='s, soft wall-clock budget per record: no further multistart or concentration level is '
                        'begun past it and the running solve is capped at the time left, so the best optimum '
                        'found so far is kept (0: unlimited; default: %(default)s)')
    p.add_argument('--no-resume', dest='resume', action='store_false',
                   help='ignore the partial results of an interrupted run and screen every record again')
    p.add_argument('--flush-every', type=int, default=5,
                   help='write the partial results after this many finished records (default: %(default)s)')
    p.add_argument('--flush-seconds', type=float, default=300,
                   help='and at least this often, in s (default: %(default)s)')
    p.add_argument('--max-rows', type=int, default=None, help='only the first N records per file (testing)')
    p.add_argument('--max-tasks-per-child', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tee', action='store_true', help='print solver/simulation output (serial debugging)')
    args = p.parse_args(argv)
    pos = list(args.positional)
    if pos and pos[-1].isdigit():
        args.n_processes = int(pos.pop())
    if len(pos) == 2:
        args.pairs = [tuple(pos)]
    elif pos:
        p.error('positional arguments: [<dset1> <dset2>] [n_processes]')
    elif args.pairs:
        args.pairs = [tuple(x.split(':')) for x in args.pairs]
    else:
        args.pairs = list(SAMPLE_PAIRS)
    return args


if __name__ == '__main__':
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    def _fmt(x):
        return str(int(x)) if float(x).is_integer() else str(x)

    run_screening(args, '%s_to_%s' % (_fmt(args.cratio_0), _fmt(args.cratio_target)))
