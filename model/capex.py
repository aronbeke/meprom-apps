'''
Capital cost (CAPEX) of the TEA process routes, per record (vectorized over a TEA results DataFrame).

Methodology and sources: model/sustainability_tea_methodology.md.

Basis
-----
* A plant of fixed annual product capacity (PLANT_CAPACITY_KG_PER_YEAR of solute 1, operated
  OPERATING_HOURS per year). The TEA gives everything per mol product (energies, solvent consumption)
  or per production rate of one NF train (specific membrane area, m2 h/mol), so every route is
  scaled to the same product rate P [mol/h] = capacity / (M_solute * operating hours).
* Purchased equipment cost: Turton et al. correlations log10(Cp0) = K1 + K2 log10(A) + K3 (log10 A)^2
  (CEPCI 397, 2001), escalated with the CEPCI. Equipment larger than the upper validity limit of the
  correlation is split into identical parallel units; equipment below the lower limit is scaled from the
  lower limit with the six-tenths rule (SCALE_EXPONENT).
* Bare module cost C_BM = Cp0 * F_BM; total module cost C_TM = TOTAL_MODULE_FACTOR * sum(C_BM)
  (contingency and fees, brownfield/existing site: no grassroots auxiliary facilities).
* Membrane elements are NOT part of CAPEX: the TEA OPEX already charges the full membrane price every
  membrane lifetime (1 year), i.e. the elements are treated as a consumable. CAPEX holds the pressure
  vessels (housings) and the high-pressure pumps of the NF stages.

Equipment per route
-------------------
* NF (ternary + binary concentration): membrane area A = specific_area * P; one pressure vessel per
  ELEMENTS_PER_VESSEL elements (TEA: 3 elements of 40 m2 in series per stage); one high-pressure pump per
  stage of the base train (no_stages), sized from the NF electricity demand (shaft power = e_elec * P,
  the TEA energy already includes the pump efficiency).
* Evaporation (multiple effect): latent heat load Q = e_heat * EVAP_EFF / (1 - HEAT_INTEGRATION) * P
  (inverse of energetics.evaporation_energy); N_EFFECTS effects, each transferring Q / N_EFFECTS over
  DT_EVAP_TOTAL / N_EFFECTS -> total area N * Q / (U_EVAP * DT_EVAP_TOTAL); condenser on the last effect.
* Extraction: mixer-settler stages from the TEA (ext_stages_A: equilibrium stages of the product branch,
  energetics.MAX_EXTRACTION_STAGES at most; N_EXTRACTION_STAGES if the column is missing); per stage a mixer (vertical vessel, combined
  feed + extractor flow held for MIXER_RESIDENCE_TIME) and a settler (horizontal vessel, area from the
  settler specific flow SETTLER_SPECIFIC_FLOW, liquid depth SETTLER_DEPTH).
'''
import numpy as np
import pandas as pd

# --- plant basis ----------------------------------------------------------------------------------------
PLANT_CAPACITY_KG_PER_YEAR = 10_000.0  # kg product (solute 1) per year
OPERATING_HOURS = 8000.0               # h/year
FEED_CONCENTRATION = 10.0              # mol/m3, TEA feed concentration of solute 1 (appdata_tea.MAX_REFERENCE_CONCENTRATION)

# --- cost index -----------------------------------------------------------------------------------------
CEPCI_BASE = 397.0     # Turton correlations (2001)
CEPCI_TARGET = 797.9   # 2023 annual average (Chemical Engineering, 2024)

# --- economics ------------------------------------------------------------------------------------------
TOTAL_MODULE_FACTOR = 1.18       # C_TM = 1.18 sum(C_BM): contingency 15 % + fees 3 % (Turton)
DISCOUNT_RATE = 0.10             # -
PLANT_LIFETIME = 10              # years
FIXED_OPEX_FRACTION = 0.18       # FCI-related manufacturing cost per year (Turton COM_d: maintenance, taxes,
                                 # insurance, supplies, FCI share of overhead/administration); labour excluded
SCALE_EXPONENT = 0.6             # cost-capacity exponent below the correlation range

# --- equipment ------------------------------------------------------------------------------------------
ELEMENT_AREA = 40.0              # m2 per spiral-wound element (energetics.initiate_separation_parameters_appdata)
ELEMENTS_PER_VESSEL = 3          # elements per stage (= per pressure vessel), TEA 'n_elements'
VESSEL_COST = 5000.0             # USD per high-pressure (~40 bar) membrane housing incl. fittings (assumption, CEPCI_TARGET year)
VESSEL_BARE_MODULE_FACTOR = 2.0  # installation, piping, instrumentation of the membrane skid
PUMP_EFFICIENCY = 0.85           # energetics pump efficiency (TEA energies are electric energy)
N_EFFECTS = 3                    # evaporator effects (steam economy 2.6 in the TEA)
EVAP_EFF = 2.6                   # TEA multiple-effect efficiency
HEAT_INTEGRATION = 0.5           # TEA heat-integration efficiency
U_EVAP = 1000.0                  # W m-2 K-1, overall heat-transfer coefficient (organic solvents)
DT_EVAP_TOTAL = 40.0             # K, total temperature difference over the effects
U_COND = 800.0                   # W m-2 K-1, condenser
DT_COND = 15.0                   # K, condenser mean temperature difference
N_EXTRACTION_STAGES = 3          # mixer-settler stages if the TEA results have no ext_stages_A (assumption)
MIXER_RESIDENCE_TIME = 2 / 60    # h (conventional mixer residence time)
SETTLER_SPECIFIC_FLOW = 5.9      # m3 m-2 h-1 (2.4 US gpm/ft2)
SETTLER_DEPTH = 1.0              # m liquid depth (assumption)
FEED_PRESSURE_BARG = 29.0        # NF feed pressure (TEA 30 bar abs)

# Turton et al. (2018) Appendix A: K1, K2, K3, (A_min, A_max), see methodology
CORRELATIONS = {
    'pump_reciprocating': (3.8696, 0.3161, 0.1220, (0.1, 200.0)),    # A: shaft power kW
    'evaporator':         (5.0238, 0.3475, 0.0703, (5.0, 1000.0)),   # forced circulation, A: m2
    'heat_exchanger':     (4.3247, -0.3030, 0.1634, (10.0, 1000.0)), # fixed tube sheet, A: m2
    'vessel_vertical':    (3.4974, 0.4485, 0.1074, (0.3, 520.0)),    # A: volume m3
    'vessel_horizontal':  (3.5565, 0.3776, 0.0905, (0.1, 628.0)),    # A: volume m3
}
PUMP_PRESSURE_CONSTANTS = (-0.245382, 0.259016, -0.01363)  # log10 Fp = C1 + C2 log P + C3 (log P)^2, P barg (10-100)
MATERIAL_FACTORS = {'pump_reciprocating': 2.4, 'vessel_vertical': 3.1, 'vessel_horizontal': 3.1,
                    'heat_exchanger': 2.73}                      # stainless steel (heat exchanger: SS/SS)
B_FACTORS = {'pump_reciprocating': (1.89, 1.35), 'vessel_vertical': (2.25, 1.82),
             'vessel_horizontal': (1.49, 1.52), 'heat_exchanger': (1.63, 1.66)}
EVAPORATOR_BARE_MODULE_FACTOR = 2.9                              # stainless steel, see methodology


def pressure_factor_pump(p_barg=None):
    p = FEED_PRESSURE_BARG if p_barg is None else p_barg
    if p < 10:
        return 1.0
    c1, c2, c3 = PUMP_PRESSURE_CONSTANTS
    lp = np.log10(p)
    return 10 ** (c1 + c2 * lp + c3 * lp ** 2)


def bare_module_factor(kind):
    if kind == 'evaporator':
        return EVAPORATOR_BARE_MODULE_FACTOR
    b1, b2 = B_FACTORS[kind]
    fp = pressure_factor_pump() if kind == 'pump_reciprocating' else 1.0
    return b1 + b2 * MATERIAL_FACTORS[kind] * fp


def set_parameters(**kw):
    '''Override module parameters (e.g. set_parameters(PLANT_CAPACITY_KG_PER_YEAR=1e5)).'''
    g = globals()
    for k, v in kw.items():
        if k not in g:
            raise KeyError(k)
        g[k] = v


def parameters():
    '''Current parameter values (for documentation / result metadata).'''
    g = globals()
    return {k: g[k] for k in g if k.isupper()}


def capital_recovery_factor(i=None, n=None):
    i = DISCOUNT_RATE if i is None else i
    n = PLANT_LIFETIME if n is None else n
    return i * (1 + i) ** n / ((1 + i) ** n - 1)


def purchased_cost(kind, size, n_units=None):
    '''
    Purchased cost [USD, CEPCI_TARGET] of the total capacity `size` (array) of equipment `kind`, split into
    n_units identical units (default: as many as the upper correlation limit requires). size <= 0 -> 0.
    '''
    K1, K2, K3, (a_min, a_max) = CORRELATIONS[kind]
    size = np.asarray(size, dtype=float)
    ok = np.isfinite(size) & (size > 0)
    s = np.where(ok, size, 1.0)
    if n_units is None:
        n = np.maximum(1, np.ceil(s / a_max))
    else:
        n = np.maximum(1, np.where(ok, np.asarray(n_units, dtype=float), 1))
        n = np.maximum(n, np.ceil(s / a_max))
    unit = s / n
    a = np.clip(unit, a_min, a_max)
    la = np.log10(a)
    # below the validity range: six-tenths scaling from the smallest correlated size
    small = np.where(unit < a_min, (unit / a_min) ** SCALE_EXPONENT, 1.0)
    cp = n * small * 10 ** (K1 + K2 * la + K3 * la ** 2) * CEPCI_TARGET / CEPCI_BASE
    cp = np.where(ok, cp, 0.0)
    return np.where(np.isfinite(size) | ~ok, cp, np.inf)


def bare_module_cost(kind, size, n_units=None):
    return bare_module_factor(kind) * purchased_cost(kind, size, n_units)


def product_rate(mw):
    '''Product rate [mol/h] of the plant for solute molar mass mw [kg/mol].'''
    return PLANT_CAPACITY_KG_PER_YEAR / (np.asarray(mw, dtype=float) * OPERATING_HOURS)


def nf_capex(specific_area, no_stages, e_elec, rate):
    '''
    Membrane skid: pressure vessels + high-pressure pumps. specific_area [m2 h/mol], no_stages of the base
    train, e_elec [J/mol], rate [mol/h]. Returns dict of bare-module costs [USD].
    '''
    specific_area = np.nan_to_num(np.asarray(specific_area, dtype=float), nan=0.0)
    area = specific_area * rate
    n_vessels = np.ceil(np.where(np.isfinite(area), area, 0) / (ELEMENT_AREA * ELEMENTS_PER_VESSEL) - 1e-9)
    vessels = VESSEL_BARE_MODULE_FACTOR * VESSEL_COST * n_vessels
    vessels = np.where(np.isfinite(area), vessels, np.inf)
    e_elec = np.nan_to_num(np.asarray(e_elec, dtype=float), nan=0.0)
    power_kw = e_elec * rate / 3600 / 1e3  # electric power [kW]
    shaft_kw = power_kw * PUMP_EFFICIENCY
    n_pumps = np.where(area > 0, np.maximum(1, np.nan_to_num(np.asarray(no_stages, dtype=float), nan=1,
                                                             posinf=1)), 0)
    pumps = np.where((area > 0) & (shaft_kw > 0), bare_module_cost('pump_reciprocating', shaft_kw, n_pumps), 0.0)
    return {'nf_vessels': vessels, 'nf_pumps': pumps, 'membrane_area': area, 'pump_power_kw': power_kw}


def evaporation_capex(e_heat, rate):
    '''Multiple-effect evaporator + condenser for an external heat demand e_heat [J/mol].'''
    e_heat = np.nan_to_num(np.asarray(e_heat, dtype=float), nan=0.0)
    latent_w = e_heat * EVAP_EFF / (1 - HEAT_INTEGRATION) * rate / 3600
    area = N_EFFECTS * latent_w / (U_EVAP * DT_EVAP_TOTAL)
    cond_area = (latent_w / N_EFFECTS) / (U_COND * DT_COND)
    evap = bare_module_cost('evaporator', area, n_units=np.full_like(area, N_EFFECTS))
    cond = bare_module_cost('heat_exchanger', cond_area)
    return {'evaporator': evap, 'condenser': cond, 'evaporator_area': area}


def extraction_stages(stages, n_rows):
    '''
    Mixer-settler stages per row: the TEA's equilibrium stages of the product branch (ext_stages_A, at least 1)
    where available and finite, else N_EXTRACTION_STAGES (TEA results without the column).
    '''
    if stages is None:
        return np.full(n_rows, float(N_EXTRACTION_STAGES))
    stages = np.asarray(stages, dtype=float)
    return np.where(np.isfinite(stages), np.maximum(stages, 1.0), float(N_EXTRACTION_STAGES))


def extraction_capex(ext_solvent_consumption, rate, active, stages=None):
    '''
    Mixer-settlers for the feed + extractor flow; active: bool array (route contains extraction);
    stages: TEA extraction stages (ext_stages_A) or None (N_EXTRACTION_STAGES).
    '''
    feed = rate / FEED_CONCENTRATION                                     # m3/h
    extractor = np.asarray(ext_solvent_consumption, dtype=float) * rate  # m3/h
    flow = feed + extractor
    n = extraction_stages(stages, len(flow))
    mixer_volume = flow * MIXER_RESIDENCE_TIME
    settler_volume = flow / SETTLER_SPECIFIC_FLOW * SETTLER_DEPTH
    cost = (bare_module_cost('vessel_vertical', mixer_volume * n, n_units=n)
            + bare_module_cost('vessel_horizontal', settler_volume * n, n_units=n))
    return {'extraction': np.where(active, cost, 0.0),
            'extraction_volume': np.where(active, mixer_volume + settler_volume, 0.0)}


def _total(parts):
    keys = [k for k in parts if k in ('nf_vessels', 'nf_pumps', 'evaporator', 'condenser', 'extraction')]
    with np.errstate(invalid='ignore'):
        return TOTAL_MODULE_FACTOR * sum(parts[k] for k in keys)


def route_capex(df, route):
    '''
    CAPEX of one TEA route for every row of df. route: 'ref' (extraction + evaporation, ext-eva),
    'nf' (ternary NF + coupled concentration, nf-cpld) or 'ext' (extraction + coupled concentration, ext-cpld).
    Returns a DataFrame with the bare-module cost items, 'capex' (total module cost, USD) and sizes.
    '''
    rate = product_rate(df['solute_mw_1'])
    stages = df['ext_stages_A'] if 'ext_stages_A' in df else None
    if route == 'ref':
        parts = {**evaporation_capex(df['ext_evap_energy'], rate),
                 **extraction_capex(df['ext_solvent_consumption'], rate, np.ones(len(df), bool), stages)}
    elif route == 'nf':
        parts = {**nf_capex(df['nf_coupled_specific_area'], df['nf_coupled_no_stages'],
                            df['nf_coupled_nf_energy'], rate),
                 **evaporation_capex(df['nf_coupled_evap_energy'], rate)}
    elif route == 'ext':
        parts = {**nf_capex(df['ext_coupled_specific_area'], df['ext_coupled_no_stages'],
                            df['ext_coupled_nf_energy'], rate),
                 **evaporation_capex(df['ext_coupled_evap_energy'], rate),
                 **extraction_capex(df['ext_solvent_consumption'], rate, np.ones(len(df), bool), stages)}
    else:
        raise ValueError(route)
    parts['capex'] = _total(parts)
    parts['rate'] = rate
    return pd.DataFrame({k: np.asarray(v, dtype=float) * np.ones(len(df)) for k, v in parts.items()},
                        index=df.index)


def annualized_capex_per_mol(capex, rate):
    '''Annualized CAPEX + fixed OPEX (maintenance etc.) per mol product [USD/mol].'''
    annual = capex * (capital_recovery_factor() + FIXED_OPEX_FRACTION)
    return annual / (rate * OPERATING_HOURS)


def capex_split_per_mol(capex, rate):
    '''(annualized CAPEX, fixed OPEX) per mol product [USD/mol].'''
    prod = rate * OPERATING_HOURS
    return capex * capital_recovery_factor() / prod, capex * FIXED_OPEX_FRACTION / prod
