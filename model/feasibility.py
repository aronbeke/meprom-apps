'''
Feasibility classes of a ternary separation record (valid TEA records only; invalid records are not analysed).

    both        ternary NF (coupled route, nf_coupled_energy) and extraction (extraction-evaporation reference,
                ext_evap_energy) are both feasible: technologies compared, reductions computed
    only_nf     only NF is feasible (extraction infeasible: no reference to reduce against)
    only_ext    only extraction is feasible
    infeasible  neither is feasible

Reporting convention: reductions (energy, GWP, cost, solvent, recovery comparisons) and technology shares are
averaged over 'both' records only; the shares of the four classes (% of valid records) are reported separately.
The classes reproduce the TEA's best_ternary: only_nf -> nanofiltration, only_ext -> extraction,
infeasible -> none.
'''
import numpy as np
import pandas as pd

FEASIBILITY_CLASSES = ['both', 'only_nf', 'only_ext', 'infeasible']
FEASIBILITY_LABELS = {'both': 'Both feasible', 'only_nf': 'Only NF feasible', 'only_ext': 'Only extraction feasible',
                      'infeasible': 'Infeasible'}
FEASIBILITY_COLUMNS = ['nf_coupled_energy', 'ext_evap_energy']


def _finite(values):
    return np.isfinite(pd.to_numeric(pd.Series(values), errors='coerce').to_numpy(dtype=float))


def nf_feasible(df):
    return _finite(df['nf_coupled_energy'])


def ext_feasible(df):
    return _finite(df['ext_evap_energy'])


def feasibility_class(df):
    '''Feasibility class per record (pd.Series of FEASIBILITY_CLASSES, index of df).'''
    nf, ext = nf_feasible(df), ext_feasible(df)
    return pd.Series(np.select([nf & ext, nf & ~ext, ~nf & ext], ['both', 'only_nf', 'only_ext'], 'infeasible'),
                     index=df.index)


def both_feasible(df):
    '''Boolean mask (numpy) of the records where NF and extraction are both feasible.'''
    return nf_feasible(df) & ext_feasible(df)


def feasibility_shares(df):
    '''% of the records in each feasibility class (dict share_<class>).'''
    cls = feasibility_class(df)
    n = len(cls)
    return {f'share_{c}': (100 * (cls == c).sum() / n if n else np.nan) for c in FEASIBILITY_CLASSES}
