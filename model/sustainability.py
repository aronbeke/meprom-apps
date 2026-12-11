'''
Sustainability layer on top of the TEA results (per record, vectorized):

1. total annualized cost (TAC) = TEA OPEX (energy + membrane, unchanged) + annualized CAPEX + fixed OPEX
   (model.capex);
2. CO2 abatement cost of the best route vs. extraction-evaporation [USD per t CO2eq avoided], with the
   energy + membrane GWP of the TEA;
3. prospective GWP under grid-decarbonization scenarios (electricity intensity scaled with scenario
   ratios), with the TEA (fossil) heat factor or electrified heat;
4. solvent burdens (GWP of production + incineration, purchase cost) of the consumed TNF dilution solvent /
   extractor: reported in the tables only (gwp_total, tac_incl_solvent), not propagated into 1-3.

The reference is always extraction + evaporation (ext-eva), the best route is the coupled route of the
best ternary technology (nf-cpld / ext-cpld), exactly as for the TEA OPEX / GWP reductions
(model.dataset_calculations, appdata_tea.national_inputs). Reductions are clipped to [0, 1] like the TEA ones.

Methodology and sources: model/sustainability_tea_methodology.md.
'''
import functools
import numpy as np
import pandas as pd

import model.capex as capex
import model.dataset_calculations as dc

DATA_DIR = 'data/appdata/sustainability/'
SOLVENT_LCA_PATH = DATA_DIR + 'solvent_lca.csv'
GRID_SCENARIO_PATH = DATA_DIR + 'grid_scenarios.csv'
SOLVENT_TABLE_PATH = 'data/appdata/solvents_appcat.csv'

REGIONS = list(dc.electricity_kg_co2_eq)          # EUR, USA, IND, CHN
SOLVENT_RECOVERY = 0.0          # fraction of the consumed solvent recovered by distillation (TEA: no recovery)
RECOVERY_REFLUX_RATIO = 1.0     # distillation of the recovered solvent: reboiler duty = (1 + R) * latent heat
EOL_INCINERATION = True         # spent solvent incinerated (stoichiometric CO2), no energy-recovery credit
ELECTRIC_HEAT_EFFICIENCY = 0.99 # electrified heat: electric (electrode) boiler, kWh heat per kWh electricity
ELECTRICITY_FLOOR = 0.03        # kg CO2eq/kWh, life-cycle floor of the scaled grid factor (low-carbon generation)
MEMBRANE_LIFETIME = dc.membrane_lifetime
COST_MEMBRANE = dc.cost_membrane
CO2EQ_MEMBRANE = dc.co2eq_membrane


# ---------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------

def _co2_from_smiles(smiles):
    '''Stoichiometric CO2 of complete combustion [kg CO2 / kg compound].'''
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    n_c = sum(a.GetSymbol() == 'C' for a in mol.GetAtoms())
    return n_c * 44.009 / Descriptors.MolWt(mol)


@functools.lru_cache(maxsize=None)
def solvent_table():
    '''
    Per solvent: density, extractor, gwp_production [kg CO2eq/kg], gwp_eol [kg CO2/kg],
    gwp_solvent (production + end of life) and price [USD/kg].
    '''
    props = pd.read_csv(SOLVENT_TABLE_PATH).set_index('solvent')
    lca = pd.read_csv(SOLVENT_LCA_PATH, comment='#').set_index('solvent')
    tab = props[['density', 'molar_mass', 'heat_of_evaporation', 'extractor', 'solvent_smiles']].join(
        lca[['gwp_production', 'gwp_status', 'biogenic', 'price_usd_kg']], how='inner')
    # fossil CO2 of incineration; biogenic carbon is climate-neutral at end of life
    tab['gwp_eol'] = [(_co2_from_smiles(s) if (EOL_INCINERATION and not b) else 0.0)
                      for s, b in zip(tab['solvent_smiles'], tab['biogenic'])]
    tab['gwp_solvent'] = tab['gwp_production'] + tab['gwp_eol']
    return tab


@functools.lru_cache(maxsize=None)
def grid_scenarios():
    '''
    Long table region, scenario, year, intensity [g CO2/kWh] (scenario source) and 'ratio' = intensity /
    intensity of the base year of the same region (row scenario == 'base'); the TEA electricity factors
    are scaled with this ratio.
    '''
    tab = pd.read_csv(GRID_SCENARIO_PATH, comment='#')
    base = tab[tab['scenario'] == 'base'].set_index('region')['intensity']
    tab['ratio'] = tab['intensity'] / tab['region'].map(base)
    return tab[tab['scenario'] != 'base'].reset_index(drop=True)


def scenario_ids():
    sc = grid_scenarios()
    return [f'{s}{y}' for s, y in sc[['scenario', 'year']].drop_duplicates().itertuples(index=False)]


# ---------------------------------------------------------------------------------------------------------
# per-record quantities
# ---------------------------------------------------------------------------------------------------------

def clipped_reduction(reference, novel):
    '''
    Vectorized model.dataset_calculations.reduction_calculation (the rule of the TEA region columns):
    reference 0 -> 0; reference infinite (extraction-evaporation infeasible) and novel not -> 1;
    both infinite -> 0; otherwise max(0, (reference - novel) / reference) (NaN -> 0).
    '''
    reference = np.asarray(reference, dtype=float)
    novel = np.asarray(novel, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        red = (reference - novel) / reference
    red = np.nan_to_num(red, nan=0, posinf=0, neginf=0)
    red = np.clip(red, 0, 1)
    ref_inf = np.isposinf(reference)
    red = np.where(ref_inf, np.where(np.isposinf(novel), 0.0, 1.0), red)
    return np.where(reference == 0, 0.0, red)


def route_inputs(df):
    '''Energies [J/mol], membrane area per mol [m2/mol] and solvent mass per mol [kg/mol] of reference and best route.'''
    best = df['best_ternary'].to_numpy()
    is_nf, is_ext = best == 'nanofiltration', best == 'extraction'
    feasible = is_nf | is_ext
    e_elec = np.where(is_nf, df['nf_coupled_nf_energy'], df['ext_coupled_nf_energy']).astype(float)
    e_heat = np.where(is_nf, df['nf_coupled_evap_energy'], df['ext_coupled_evap_energy']).astype(float)
    e_elec = np.where(feasible, e_elec, np.inf)
    e_heat = np.where(feasible, e_heat, np.inf)
    spec = df['specific_membrane_area'].to_numpy(dtype=float)
    with np.errstate(invalid='ignore'):
        area_per_mol = np.where(spec == 0, 0.0, spec / MEMBRANE_LIFETIME)

    tab = solvent_table()
    solvent = df['solvent'].to_numpy()
    rho_solvent = pd.Series(solvent).map(tab['density']).to_numpy(dtype=float)
    extractor = pd.Series(solvent).map(tab['extractor'])
    rho_extractor = extractor.map(tab['density']).to_numpy(dtype=float)
    # negative consumptions (numerical artefacts of the TEA) are invalid -> NaN (no reduction counted)
    v_ext = df['ext_solvent_consumption'].to_numpy(dtype=float)
    v_tnf = df['tnf_solvent_consumption'].to_numpy(dtype=float)
    m_ext = np.where(v_ext < 0, np.nan, v_ext) * rho_extractor
    m_tnf = np.where(v_tnf < 0, np.nan, v_tnf) * rho_solvent
    m_best = np.where(is_nf, m_tnf, m_ext)
    # recovered solvent: distillation heat [J/mol product] = (1 + R) * dH_vap * recovered moles
    q_ext = extractor.map(tab['heat_of_evaporation'] / tab['molar_mass']).to_numpy(dtype=float)  # J/kg
    q_solvent = pd.Series(solvent).map(tab['heat_of_evaporation'] / tab['molar_mass']).to_numpy(dtype=float)
    q_best = np.where(is_nf, q_solvent, q_ext)
    rec_factor = (1 + RECOVERY_REFLUX_RATIO) * SOLVENT_RECOVERY
    return {'e_recovery_ref': rec_factor * m_ext * q_ext, 'e_recovery_best': rec_factor * m_best * q_best,
            'is_nf': is_nf, 'is_ext': is_ext, 'feasible': feasible,
            'e_heat_ref': df['ext_evap_energy'].to_numpy(dtype=float), 'e_heat': e_heat, 'e_elec': e_elec,
            'area_per_mol': area_per_mol,
            'm_solvent_ref': m_ext * (1 - SOLVENT_RECOVERY), 'm_solvent_best': m_best * (1 - SOLVENT_RECOVERY),
            'solvent_ref': extractor.to_numpy(), 'solvent_best': np.where(is_nf, solvent, extractor.to_numpy())}


def solvent_burdens(x):
    '''Solvent GWP [kg CO2eq/mol] and purchase cost [USD/mol] of reference and best route.'''
    tab = solvent_table()
    out = {}
    for k in ('ref', 'best'):
        names = pd.Series(x[f'solvent_{k}'])
        m = x[f'm_solvent_{k}']
        out[f'solvent_gwp_{k}'] = m * names.map(tab['gwp_solvent']).to_numpy(dtype=float)
        out[f'solvent_cost_{k}'] = m * names.map(tab['price_usd_kg']).to_numpy(dtype=float)
    return out


def capex_terms(df, x):
    '''CAPEX [USD] and annualized CAPEX + fixed OPEX per mol [USD/mol] of the reference and the best route.'''
    ref = capex.route_capex(df, 'ref')
    nf = capex.route_capex(df, 'nf')
    ext = capex.route_capex(df, 'ext')
    best = pd.DataFrame({k: np.where(x['is_nf'], nf[k].to_numpy(), ext[k].to_numpy()) for k in nf.columns},
                        index=df.index)
    out = {'capex_ref': ref['capex'].to_numpy(), 'capex_best': best['capex'].to_numpy(),
           'membrane_area_best': best['membrane_area'].to_numpy(), 'plant_rate': ref['rate'].to_numpy()}
    for k, d in (('ref', ref), ('best', best)):
        acc, fixed = capex.capex_split_per_mol(d['capex'].to_numpy(), d['rate'].to_numpy())
        out[f'capex_annual_{k}'] = acc
        out[f'fixed_opex_{k}'] = fixed
    out['capex_best'] = np.where(x['feasible'], out['capex_best'], np.inf)
    return out


def regional_metrics(x, s, c, region, elec_factor=None, heat_factor=None, elec_price=None, heat_price=None):
    '''
    OPEX, GWP and TAC of reference / best route in one region [per mol]. Factors per kWh; defaults: TEA
    region factors (model.dataset_calculations).
    '''
    ce = (dc.electricity_kg_co2_eq[region] if elec_factor is None else elec_factor) / 3.6e6
    ch = (dc.heat_kg_co2_eq[region] if heat_factor is None else heat_factor) / 3.6e6
    se = (dc.electricity_usd[region] if elec_price is None else elec_price) / 3.6e6
    sh = (dc.heat_usd[region] if heat_price is None else heat_price) / 3.6e6
    with np.errstate(invalid='ignore', over='ignore'):
        m = {'opex_ref': sh * x['e_heat_ref'],
             'opex_best': sh * x['e_heat'] + se * x['e_elec'] + COST_MEMBRANE * x['area_per_mol'],
             'gwp_energy_ref': ch * x['e_heat_ref'],
             'gwp_energy_best': ch * x['e_heat'] + ce * x['e_elec'] + CO2EQ_MEMBRANE * x['area_per_mol']}
        # reported in the tables only (not propagated): solvent production / incineration / purchase
        m['gwp_total_ref'] = m['gwp_energy_ref'] + s['solvent_gwp_ref'] + ch * x['e_recovery_ref']
        m['gwp_total_best'] = m['gwp_energy_best'] + s['solvent_gwp_best'] + ch * x['e_recovery_best']
        # TAC = TEA OPEX + annualized CAPEX + FCI-related fixed OPEX
        m['tac_ref'] = m['opex_ref'] + c['capex_annual_ref'] + c['fixed_opex_ref']
        m['tac_best'] = m['opex_best'] + c['capex_annual_best'] + c['fixed_opex_best']
        m['tac_incl_solvent_ref'] = m['tac_ref'] + s['solvent_cost_ref'] + sh * x['e_recovery_ref']
        m['tac_incl_solvent_best'] = m['tac_best'] + s['solvent_cost_best'] + sh * x['e_recovery_best']
    return m


def abatement_cost(cost_ref, cost_best, gwp_ref, gwp_best, feasible):
    '''USD per t CO2eq avoided by the best route; NaN if it does not avoid emissions (or is infeasible).'''
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        d_gwp = gwp_ref - gwp_best
        ac = 1000 * (cost_best - cost_ref) / d_gwp
    ok = feasible & np.isfinite(ac) & (d_gwp > 0)
    return np.where(ok, ac, np.nan)


REDUCTION_METRICS = ('opex', 'gwp_energy', 'tac', 'tac_incl_solvent', 'gwp_total')


def _reduction(m, k, none):
    return np.where(none, 0.0, clipped_reduction(m[f'{k}_ref'], m[f'{k}_best']))


def record_metrics(df):
    '''
    Returns (records, reductions), both with the index of df:
      records:    per-record values written to the result files (CAPEX, solvent terms, TAC reductions,
                  abatement costs);
      reductions: every reduction per record (incl. OPEX / energy GWP of the TEA and the decarbonization
                  scenarios), aggregated into the statistics, not written per record.
    Rows whose best configuration is 'none' get zero reductions and NaN abatement costs (as in the TEA).
    Abatement costs use the energy + membrane GWP of the TEA (solvent burdens are not propagated):
    OPEX basis (TEA OPEX) and TAC basis (OPEX + CAPEX).
    '''
    x = route_inputs(df)
    s = solvent_burdens(x)
    c = capex_terms(df, x)
    none = (df['best_configuration'] == 'none').to_numpy() | ~x['feasible']
    rec, red = {**s, **c}, {}
    for r in REGIONS:
        m = regional_metrics(x, s, c, r)
        for k in REDUCTION_METRICS:
            red[f'{r}_{k}_reduction'] = _reduction(m, k, none)
        rec[f'{r}_tac_reduction'] = red[f'{r}_tac_reduction']
        for basis in ('opex', 'tac'):
            rec[f'{r}_abatement_cost_{basis}'] = abatement_cost(m[f'{basis}_ref'], m[f'{basis}_best'], m['gwp_energy_ref'],
                                                                m['gwp_energy_best'], ~none)
        # decarbonization scenarios: electricity intensity scaled; TEA (fossil) heat factor or electrified heat
        sc = grid_scenarios()
        for row in sc[sc['region'] == r].itertuples(index=False):
            ce = max(dc.electricity_kg_co2_eq[r] * row.ratio, ELECTRICITY_FLOOR)
            for heat, ch in (('fossilheat', dc.heat_kg_co2_eq[r]), ('elheat', ce / ELECTRIC_HEAT_EFFICIENCY)):
                ms = regional_metrics(x, s, c, r, elec_factor=ce, heat_factor=ch)
                red[f'{r}_gwp_energy_reduction_{row.scenario}{row.year}_{heat}'] = _reduction(ms, 'gwp_energy', none)
        ms = regional_metrics(x, s, c, r, heat_factor=dc.electricity_kg_co2_eq[r] / ELECTRIC_HEAT_EFFICIENCY)
        red[f'{r}_gwp_energy_reduction_base_elheat'] = _reduction(ms, 'gwp_energy', none)
    return pd.DataFrame(rec, index=df.index), pd.DataFrame(red, index=df.index)


def sensitivity(df, capacity_kg_per_year=None, capex_parameters=None, regions=REGIONS):
    '''TAC reductions per record for another plant capacity [kg/year] and/or model.capex parameters (dict).'''
    old_cap = capex.PLANT_CAPACITY_KG_PER_YEAR
    old_par = {k: capex.parameters()[k] for k in (capex_parameters or {})}
    try:
        if capex_parameters:
            capex.set_parameters(**capex_parameters)
        if capacity_kg_per_year is not None:
            capex.set_parameters(PLANT_CAPACITY_KG_PER_YEAR=capacity_kg_per_year)
        x = route_inputs(df)
        s = solvent_burdens(x)
        c = capex_terms(df, x)
        none = (df['best_configuration'] == 'none').to_numpy() | ~x['feasible']
        return pd.DataFrame({f'{r}_tac_reduction': _reduction(regional_metrics(x, s, c, r), 'tac', none)
                             for r in regions}, index=df.index)
    finally:
        capex.set_parameters(PLANT_CAPACITY_KG_PER_YEAR=old_cap, **old_par)


def country_metrics(x, s, c, country):
    '''Reductions with the national energy prices / GWP factors of one country row.'''
    m = regional_metrics(x, s, c, 'EUR', elec_factor=country.e_kg_co2_eq, heat_factor=country.h_kg_co2_eq,
                         elec_price=country.s_e_usd_kwh, heat_price=country.s_h_usd_kwh)
    return {k: clipped_reduction(m[f'{k}_ref'], m[f'{k}_best']) for k in REDUCTION_METRICS}
