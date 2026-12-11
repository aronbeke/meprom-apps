'''
Pareto fronts of the ternary nanofiltration (TNF) superstructure for an appdata case study (impurity removal,
product in the retentate). The problem is built exactly as in the optimization screening
(appdata_opti_screening.build_pm / adjust_model: TEA feed flow and concentrations, classical solution-diffusion
model, solute permeances inferred from the predicted rejections at 30 bar, TEA membrane geometry,
solubility limits, pressure exchanger), but with a FULL n-stage superstructure: split feed, any stage-to-stage
retentate / permeate routing (recycles included) and solvent dilution into any stage, the total dilution being
capped at DILUTION_CAP_FACTOR x the dilution of the TEA cascade.

One front per parameter sample (sample_idx) of the TEA file, so the spread of the fronts is the input uncertainty.

Modes (ipopt on PATH, e.g. the meprom-apps conda environment):
  python pareto_optimizer.py probe [-n 6]   optional feasibility scan: max. separation factor (SF) at recovery levels
  python pareto_optimizer.py run   [-n 6]   fronts, solved in this order (10 levels each):
        sf_rec : max SF            s.t. product recovery >= RECOVERY_LEVELS
        e_sf   : min molar energy  s.t. SF >= SF_LEVELS (no recovery floor, E_RECOVERY_FLOORS = [0]); SF levels
                 above the sample's max SF on its sf_rec front are skipped
        Every finished problem is appended to <output>.partial.jsonl; a rerun skips the solved problems.
        --retry-failed [--max-failed-starts 0] re-solves the problems stored as no_solution.
  python pareto_optimizer.py validate       re-simulates every optimal solution of the run output with the
                                            sequential-modular simulator (optimization.nf_simulation) and writes
                                            <name>_validation.csv (optimizer vs simulation; no IPOPT needed).
                                            Needs run outputs with full-precision designs (appdata_opti_screening
                                            .extract_solution since 2026-11-30): the older 4-decimal split
                                            fractions do not close the recycle balances. Every run also stores
                                            the in-run validation (sim_energy, sim_separation_factor, sim_recovery).

Output (results_appdata/pareto/):
  <name>_<fronts>_all.csv               every solved problem (all multistarts' best per problem); run writes
                                        <name>_sf_rec_all.csv, <name>_e_sf_all.csv and <name>_sf_rec_e_sf_all.csv
  <name>_validation.csv                 optimizer (IPOPT) vs re-simulated recovery, separation factor and molar
                                        energy of every optimal solution (appdata_figures_pareto.pareto_sim_vs_opt)
  <name>_sample{k}_pareto.csv           non-dominated e_sf front of sample k (columns
                                        separation_factor, molar_energy [J/mol], recovery, ...), read by
                                        appdata_figures_pareto.py (python appdata_figures.py pareto)
Units of the stored results: SI (J/mol, Pa, m3/s, m3/mol), see units.md.
'''
import os
import sys
import time
import ast
import argparse
import warnings

import numpy as np
import pandas as pd

CASE = dict(dset1='fda', dset2='retro', solvent='Acetonitrile', pair_idx=1953, suffix='_10_to_100',
            name='ospemifene_bromophenoxyethanol')   # previous case: pair_idx 1252, tamoxifen_bromodimethylethylamine
OUT_DIR = 'results_appdata/pareto/'

N_STAGES = 4                 # full superstructure stages
DILUTION_CAP_FACTOR = 2.0    # total dilution <= factor x TEA cascade dilution (as in the screening)
N_STARTS = 6                 # successful initializations per problem (structured + random)
INIT_ATTEMPTS = 15           # random initialization attempts per start
MAX_FAILED_STARTS = 3        # give up a problem after this many initialized starts without an optimum (no success yet;
                             # 0: never, all N_STARTS are tried); --max-failed-starts
RETRY_FAILED = False         # --retry-failed: re-solve problems stored as no_solution (new random starts)
RETRY_SEED_OFFSET = 500000   # seed offset of a retry, so its random initializations differ from the first attempt

# Two fronts, 10 levels each. sf_rec: max SF at recovery >= level. e_sf: min molar energy at SF >= level, without a
# recovery constraint (recovery floor 0): the molar energy is per mol of recovered product, so low-recovery designs
# are already penalized (probe scan of the previous case: ~1e8 J/mol at recovery 0.3 vs ~5e6 J/mol at 0.5-0.95);
# the recovery reached along the e_sf front is reported. The process target (c ratio 10 -> 100) is SF = 10.
# e_sf levels above the sample's max SF on the sf_rec front (x PRUNE_FACTOR) are skipped, so sf_rec is solved first.
PROBE_RECOVERY_LEVELS = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
RECOVERY_LEVELS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
SF_LEVELS = [2, 3, 5, 7.5, 10, 15, 20, 30, 50, 70]
E_RECOVERY_FLOORS = [0.0]
REFERENCE_RECOVERY_FLOOR = 0.0   # front exported as <name>_sample{k}_pareto.csv
PRUNE_FACTOR = 1.1


# ---------------------------------------------------------------------------------------------

# Limits: every stage cut <= STAGE_CUT_MAX (the TEA cascade value; elements are in series, so it also bounds every
# element cut); every concentration variable, also inside the elements and at the membrane surface,
# <= max(50, CF_CAP x max feed concentration) mol/m3 (the screening's cap); bulk concentrations <= 0.95 x solubility
# (screening default). The stage cut bounds a single pass only: without a concentration cap, recycle loops
# concentrate the product to > 400 g/L, far outside the dilute-solution transport model.
# MASS_CONC_MAX > 0 adds a total solute mass concentration limit (g/L) on the bulk concentrations (sensitivity).
# Non-default values tag the outputs: _sc<cut>, _cf<cap>, _mc<g/L>.
STAGE_CUT_MAX = 0.75   # --stage-cut-max
CF_CAP = 20.0          # --cf-cap (0: off)
MASS_CONC_MAX = 0.0    # g/L, --mass-conc-max (0: off)
SIM_EPSILON = 0.01     # re-simulation (validation): recycle flow convergence tolerance, % of the feed flow
SIM_MAX_ITER = 2000    # re-simulation: max. sequential-modular iterations (~20 s per design at 300 iterations)


def screening_args():
    import appdata_opti_screening as scr
    args = scr.parse_args([])
    args.concentration_factor_cap = CF_CAP
    args.stage_cut_max = STAGE_CUT_MAX
    args.mass_concentration_max = MASS_CONC_MAX
    args.full_superstructure_max_stages = 99   # always the full superstructure
    args.n_starts, args.init_attempts = N_STARTS, INIT_ATTEMPTS
    args.ipopt_max_cpu_time = 900
    return args


def case_rows():
    import appdata_vis_common as V
    df = V.load_tea(CASE['dset1'], CASE['dset2'], CASE['solvent'], CASE['suffix'])
    rows = df[df['pair_idx'] == CASE['pair_idx']].sort_values('sample_idx')
    if rows.empty:
        raise SystemExit(f'pair_idx {CASE["pair_idx"]} not found')
    return rows


def problem(row, args):
    '''TEA-consistent problem data of one parameter sample (same steps as appdata_opti_screening.optimize_record).'''
    import appdata_opti_screening as scr
    row = row.copy()
    c_feed = scr.tea_feed_concentrations(row, args.cratio_0)
    F_feed = scr.tea_feed_flow(row['permeance'])
    feed_scale = scr.tea_feed_scale(row, c_feed, F_feed)
    c_feed_tnf = [c * feed_scale for c in c_feed]
    product = 'retentate' if row['solute_rejection_1'] >= row['solute_rejection_2'] else 'permeate'
    assert product == 'retentate', 'only retentate-product cases are implemented here'
    for i in (1, 2):
        row['_opt_L_%d' % i] = scr.infer_solute_permeance(row['solute_rejection_%d' % i], row['solute_molar_volume_%d' % i],
                                                          row['permeance'], args.rejection_pressure,
                                                          args.rejection_temperature, args.sd_model)
    F_dil_max = DILUTION_CAP_FACTOR * scr.tea_tnf_dilution(row['nf_evap_no_stages'], F_feed, product)
    return dict(row=row, c_feed=c_feed_tnf, F_feed=F_feed, F_dil_max=F_dil_max, product=product)


def solve_problem(prob, kind, level, rec_floor, args, seed):
    '''
    kind 'sf_rec': max SF s.t. recovery >= level; 'e_sf': min molar energy s.t. SF >= level, recovery >= rec_floor.
    Multistart; returns the best solution dict (+ validation) or None.
    '''
    import appdata_opti_screening as scr
    rng = np.random.default_rng(seed)
    H = scr.H
    product, n = prob['product'], N_STAGES

    if kind == 'sf_rec':
        constraints, objective, rec_lb, sf_target = {'retentate_recovery': level}, 'retentate_separation_factor', 0.0, None
    else:
        constraints, objective, rec_lb, sf_target = {'retentate_separation_factor': level}, 'retentate_molar_power', rec_floor, level

    def pm_builder():
        return scr.build_pm(prob['row'], [0, 1], prob['c_feed'], prob['F_feed'] * H, prob['F_dil_max'] * H, n, product,
                            args, recovery_lb=rec_lb)

    inits = [scr.structured_init(n, product, f, 1.0, scr.TEA_P0 / 1e5, recycle=r)
             for f in (0.25, 0.1) for r in (0.0, 0.3)]
    best, n_feas, n_opt, attempts = None, 0, 0, 0
    while n_feas < args.n_starts and attempts < args.n_starts * args.init_attempts:
        attempts += 1
        pp = inits.pop(0) if inits else scr.random_init(n, scr.TEA_P0 / 1e5, rng, True)
        pm, pm_sim = pm_builder()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = scr.try_initialize(constraints, objective, pm, pm_sim, pp, product, sf_target, False)
        if model is None:
            continue
        n_feas += 1
        ok = scr.solve_ipopt(model, args)
        if ok:
            sol = scr.extract_solution(model, pm, product)
            if kind == 'e_sf':
                ok = sol['separation_factor'] >= level * (1 - 1e-3) and sol['recovery'] >= rec_floor * (1 - 1e-3)
            else:
                ok = sol['recovery'] >= level * (1 - 1e-3)
        if not ok:
            if n_opt == 0 and MAX_FAILED_STARTS > 0 and n_feas >= MAX_FAILED_STARTS:
                break   # likely infeasible level: no optimum from MAX_FAILED_STARTS different starts
            continue
        n_opt += 1
        better = (best is None or (sol['separation_factor'] > best['separation_factor'] if kind == 'sf_rec'
                                   else sol['energy'] < best['energy']))
        if better:
            best, best_pm_sim, best_streams = sol, pm_sim, stream_table(model, n)
    if best is None:
        return None, n_feas, n_opt
    # validation: warm-started from the optimizer's stream table (is the solution a converged steady state of the
    # simulator?) and from empty recycles (does the simulator alone reach the same steady state?)
    sim = simulate_design(best_pm_sim, best['process_parameters'], product, warm_start=best_streams)
    cold = simulate_design(best_pm_sim, best['process_parameters'], product)
    best = {k: v for k, v in best.items() if k != 'process_parameters'}
    best.update(sim_energy=sim['molar_energy'], sim_separation_factor=sim['separation_factor'],
                sim_recovery=sim['recovery'], sim_valid=sim['valid'], sim_iterations=sim['iterations'],
                sim_cold_energy=cold['molar_energy'], sim_cold_separation_factor=cold['separation_factor'],
                sim_cold_recovery=cold['recovery'], sim_cold_valid=cold['valid'], sim_cold_iterations=cold['iterations'],
                stage_streams=str({k: v for k, v in best_streams.items()}))
    return best, n_feas, n_opt


def stream_table(model, n):
    '''Stage stream table of an optimizer solution (simulation units: m3/h, mol/m3, bar): recycle flows
    Lambda_mx / Pi_mx [origin, target] and per stage F0, C0, Fr, Cr, Fp, Cp, stage cut (warm start of the simulator,
    stored as stage_streams for manual inspection).'''
    from pyomo.environ import value
    S = model.stages
    ns = len(list(S[0].C0.keys()))
    r = lambda x: float(value(x))
    t = dict(Lambda_mx=[[r(model.Lambda[i, j]) for j in range(n)] for i in range(n)],
             Pi_mx=[[r(model.Pi[i, j]) for j in range(n)] for i in range(n)],
             F0=[r(S[i].F0) for i in range(n)], C0=[[r(S[i].C0[s]) for s in range(ns)] for i in range(n)],
             Fr=[r(S[i].Fr) for i in range(n)], cr=[[r(S[i].Cr[s]) for s in range(ns)] for i in range(n)],
             Fp=[r(S[i].Fp) for i in range(n)], cp=[[r(S[i].Cp[s]) for s in range(ns)] for i in range(n)])
    t['stage_cut'] = [fp / f0 if f0 > 1e-12 else 0.0 for fp, f0 in zip(t['Fp'], t['F0'])]
    return t


def simulate_design(pm_sim, pp, product='retentate', warm_start=None):
    '''
    Re-simulates a design (process parameters pp in the optimizer's normalized form) with the sequential-modular
    simulator, from empty recycles or warm-started from a stream table (stream_table). Returns dict(recovery,
    separation_factor, molar_energy [J/mol], valid, iterations). valid = 0 if the recycle iteration did not converge,
    an element solve failed (NaN replaced by 0 in the simulator) or the product flow vanished.
    '''
    import optimization.nf_simulation
    import contextlib, io
    pp = {k: (np.where(np.abs(v) < 1e-6, 0.0, np.clip(v, 0, None)) if isinstance(v, np.ndarray) else v)
          for k, v in pp.items()}
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter('ignore')
            nf = optimization.nf_simulation.NFSystem(pm_sim, pp)
            # tight recycle convergence: the default (1 % on flows, <= 100 iterations) stops early in concentrating
            # recycle loops, where the concentrations converge much more slowly than the flows
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                nf.simulate(epsilon=SIM_EPSILON, max_iter=SIM_MAX_ITER, warm_start=warm_start)
            desc, _ = nf.compute_descriptors()
    except Exception:
        return dict(recovery=np.nan, separation_factor=np.nan, molar_energy=np.nan, valid=0.0, iterations=np.nan)
    side = 'retentate' if product == 'retentate' else 'permeate'
    mol_flow = desc[f'{side}_flow_rate'] * desc[f'c_{side}'][0]
    recovery = float(np.ravel(desc[f'{side}_recovery'])[0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sf = float(desc[f'{side}_separation_factor'][0, 1])
    iters = [int(l.split('after')[1].split()[0]) for l in buf.getvalue().splitlines() if 'converged after' in l]
    valid = (nf.nan_events == 0 and mol_flow > 0 and recovery > 1e-6 and np.isfinite(sf))
    return dict(recovery=recovery, separation_factor=sf,
                molar_energy=float(desc['total_power'] / mol_flow) if mol_flow > 0 else np.inf,   # (Pa m3/h)/(mol/h)
                valid=float(valid), iterations=iters[-1] if iters else np.nan)


def stored_process_parameters(rec):
    '''Process parameters of a stored solution (row of the run output) in the optimizer's normalized form.'''
    import ast
    P = lambda v: np.array(ast.literal_eval(v)) if isinstance(v, str) else np.asarray(v)
    return {'p_feed': rec['p_feed'], 'pp_list': P(rec['pp_list']), 'LambdaNorm_mx': P(rec['LambdaNorm']),
            'PiNorm_mx': P(rec['PiNorm']), 'dNorm_vector': P(rec['dNorm']), 'fNorm_vector': P(rec['fNorm'])}


def validate(all_path, out_path):
    '''Optimizer vs re-simulated performance of every optimal solution of a run output (validation of the
    equation-oriented optimization model against the sequential-modular simulator).'''
    import appdata_opti_screening as scr
    args = screening_args()
    rows = case_rows()
    df = pd.read_csv(all_path)
    df = df[df['status'] == 'optimal']
    out = []
    for _, r in df.iterrows():
        prob = problem(rows[rows['sample_idx'] == r['sample_idx']].iloc[0], args)
        _, pm_sim = scr.build_pm(prob['row'], [0, 1], prob['c_feed'], prob['F_feed'] * scr.H, prob['F_dil_max'] * scr.H,
                                 N_STAGES, prob['product'], args)
        pp = stored_process_parameters(r)
        streams = r.get('stage_streams')
        warm = ast.literal_eval(streams) if isinstance(streams, str) else None   # runs since 2026-12-01
        sim = simulate_design(pm_sim, pp, prob['product'], warm_start=warm) if warm else {}
        cold = simulate_design(pm_sim, pp, prob['product'])
        out.append(dict(sample_idx=r['sample_idx'], kind=r['kind'], level=r['level'], recovery_floor=r['recovery_floor'],
                        opt_recovery=r['recovery'], opt_separation_factor=r['separation_factor'],
                        opt_molar_energy=r['molar_energy'], **{f'sim_{k}': v for k, v in sim.items()},
                        **{f'sim_cold_{k}': v for k, v in cold.items()}))
    res = pd.DataFrame(out)
    for pre in ('sim', 'sim_cold'):
        if f'{pre}_valid' not in res:
            continue
        for k in ('recovery', 'separation_factor', 'molar_energy'):
            res[f'rel_dev_{pre[4:] + "_" if pre != "sim" else ""}{k}'] = (res[f'{pre}_{k}'] - res[f'opt_{k}']) / res[f'opt_{k}']
    res.to_csv(out_path, index=False)
    print('Saved', out_path, f'({len(res)} solutions; valid warm-started: {int(res.get("sim_valid", pd.Series(dtype=float)).sum())}, '
          f'cold: {int(res["sim_cold_valid"].sum())})')
    print(res.groupby('kind')[[c for c in res.columns if c.startswith('rel_dev_')]].median().round(3))
    return res


def _task(task):
    k, kind, level, rec_floor, seed = task
    args = screening_args()
    rows = case_rows()
    prob = problem(rows[rows['sample_idx'] == k].iloc[0], args)
    t = time.time()
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):   # the initialization routines print a lot
        sol, n_feas, n_opt = solve_problem(prob, kind, level, rec_floor, args, seed)
    rec = dict(sample_idx=k, kind=kind, level=level, recovery_floor=rec_floor, feasible_inits=n_feas,
               optimal_starts=n_opt, time_s=time.time() - t, status='optimal' if sol else 'no_solution',
               feed_flow=prob['F_feed'], c_feed_main=prob['c_feed'][0], c_feed_impurity=prob['c_feed'][1],
               dilution_cap=prob['F_dil_max'])
    if sol:
        rec.update(separation_factor=sol['separation_factor'], molar_energy=sol['energy'], recovery=sol['recovery'],
                   **{k2: v for k2, v in sol.items() if k2 not in ('separation_factor', 'energy', 'recovery')})
    print(f"sample {k} {kind} level {level} floor {rec_floor}: {rec['status']}"
          + (f" SF {rec['separation_factor']:.2f} E {rec['molar_energy']:.3g} J/mol rec {rec['recovery']:.3f}"
             f" dil {rec['dilution_flow']:.2e} m3/s" if sol else '') + f" ({rec['time_s']:.0f} s)", flush=True)
    return rec


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _task_key(sample_idx, kind, level, rec_floor):
    return (int(sample_idx), kind, float(level), None if rec_floor is None else float(rec_floor))


def run(tasks, out_path, n_processes):
    '''Solve the tasks; every finished problem is appended to <out_path>.partial.jsonl at once, so a run that is
    killed (e.g. by the SLURM time limit) keeps its results, and a rerun with the same arguments skips them.
    With RETRY_FAILED (--retry-failed), problems stored only as no_solution are solved again with new random starts
    (seed + RETRY_SEED_OFFSET); per problem, an optimal record wins over no_solution, otherwise the latest one.'''
    import json
    partial = out_path.replace('.csv', '.partial.jsonl')
    done, solved = set(), set()
    if os.path.exists(partial):
        with open(partial) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    key = _task_key(r['sample_idx'], r['kind'], r['level'], r['recovery_floor'])
                    done.add(key)
                    if r.get('status') == 'optimal':
                        solved.add(key)
    skip = solved if RETRY_FAILED else done
    todo = [t for t in tasks if _task_key(*t[:4]) not in skip]
    if RETRY_FAILED:
        todo = [t[:4] + (t[4] + RETRY_SEED_OFFSET,) for t in todo]
    print(f'{len(tasks)} problems, {len(tasks) - len(todo)} already done in {partial}, {len(todo)} to run'
          + (' (retrying no_solution)' if RETRY_FAILED else ''), flush=True)
    with open(partial, 'a') as fh:
        def keep(rec):
            fh.write(json.dumps(rec, default=_json_default) + '\n')
            fh.flush()
        if n_processes > 1 and todo:
            import multiprocessing
            with multiprocessing.Pool(n_processes, maxtasksperchild=4) as pool:
                for rec in pool.imap_unordered(_task, todo, chunksize=1):
                    keep(rec)
        else:
            for t in todo:
                keep(_task(t))
    wanted = {_task_key(*t[:4]) for t in tasks}
    best = {}
    with open(partial) as fh:
        for r in (json.loads(l) for l in fh if l.strip()):
            key = _task_key(r['sample_idx'], r['kind'], r['level'], r['recovery_floor'])
            if key in wanted and not (best.get(key, {}).get('status') == 'optimal' and r.get('status') != 'optimal'):
                best[key] = r
    df = pd.DataFrame(list(best.values())).sort_values(['kind', 'recovery_floor', 'sample_idx', 'level'])
    df.to_csv(out_path, index=False)
    print('Saved', out_path)
    return df


def export_fronts(df):
    '''Non-dominated e_sf points per sample at the reference recovery floor -> <name>_sample{k}_pareto.csv.'''
    sub = df[(df['kind'] == 'e_sf') & (df['status'] == 'optimal') & np.isclose(df['recovery_floor'], REFERENCE_RECOVERY_FLOOR)]
    for k, g in sub.groupby('sample_idx'):
        g = g.sort_values('separation_factor')
        # non-dominated: higher SF needs higher energy (drop points beaten by a cheaper point with higher SF)
        keep = [i for i, r in g.iterrows()
                if not ((g['separation_factor'] >= r['separation_factor'] - 1e-9) & (g['molar_energy'] < r['molar_energy'] - 1e-9)).any()]
        path = OUT_DIR + f"{CASE['name']}_sample{k}_pareto.csv"
        g.loc[keep].to_csv(path, index=False)
        print('Saved', path, len(keep), 'points')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['probe', 'run', 'validate'])
    p.add_argument('-n', '--n-processes', type=int, default=1)
    p.add_argument('--samples', type=int, nargs='+', default=None, help='parameter samples (default: all)')
    p.add_argument('--fronts', nargs='+', default=['sf_rec', 'e_sf'], choices=['sf_rec', 'e_sf'])
    p.add_argument('--pair-idx', type=int, default=None, help='case pair (default: CASE pair_idx)')
    p.add_argument('--name', default=None, help='case name used in the output files (default: CASE name / pair<idx>)')
    p.add_argument('--retry-failed', action='store_true',
                   help='re-solve the problems stored as no_solution (new random starts); combine with '
                        '--max-failed-starts 0 to try all starts')
    p.add_argument('--max-failed-starts', type=int, default=MAX_FAILED_STARTS,
                   help=f'give up a problem after this many failed starts without an optimum (default {MAX_FAILED_STARTS}; 0: never)')
    p.add_argument('--stage-cut-max', type=float, default=STAGE_CUT_MAX,
                   help=f'max. stage cut of every stage (default {STAGE_CUT_MAX}; other values tag the outputs _sc<cut>)')
    p.add_argument('--mass-conc-max', type=float, default=MASS_CONC_MAX,
                   help='max. total solute mass concentration of the bulk concentrations, g/L (default 0: off; '
                        'other values tag the outputs _mc<value>)')
    p.add_argument('--cf-cap', type=float, default=CF_CAP,
                   help='concentration cap, x max feed concentration (min. 50 mol/m3), on every concentration '
                        'variable (default 20 as in the screening; 0: off; other values tag the outputs _cf<cap>)')
    a = p.parse_args()
    if a.pair_idx is not None and a.pair_idx != CASE['pair_idx']:
        CASE['pair_idx'], CASE['name'] = a.pair_idx, f'pair{a.pair_idx}'
    if a.name:
        CASE['name'] = a.name
    CF_CAP, STAGE_CUT_MAX, MASS_CONC_MAX = a.cf_cap, a.stage_cut_max, a.mass_conc_max
    RETRY_FAILED, MAX_FAILED_STARTS = a.retry_failed, a.max_failed_starts
    if STAGE_CUT_MAX != 0.75:
        CASE['name'] += f'_sc{STAGE_CUT_MAX:g}'
    if MASS_CONC_MAX != 0.0:
        CASE['name'] += f'_mc{MASS_CONC_MAX:g}'
    if CF_CAP != 20.0:
        CASE['name'] += f'_cf{CF_CAP:g}'
    if a.mode == 'validate':
        tag = '_'.join(a.fronts)
        validate(OUT_DIR + f"{CASE['name']}_{tag}_all.csv", OUT_DIR + f"{CASE['name']}_validation.csv")
        sys.exit()

    os.makedirs(OUT_DIR, exist_ok=True)
    samples = a.samples if a.samples is not None else case_rows()['sample_idx'].tolist()
    if a.mode == 'probe':
        tasks = [(k, 'sf_rec', r, None, 1000 * k + i) for k in samples for i, r in enumerate(PROBE_RECOVERY_LEVELS)]
        run(tasks, OUT_DIR + f"{CASE['name']}_probe_all.csv", a.n_processes)
    else:
        tag = '_'.join(a.fronts)
        dfs = []
        if 'sf_rec' in a.fronts:
            tasks = [(k, 'sf_rec', r, None, 1000 * k + i) for k in samples for i, r in enumerate(RECOVERY_LEVELS)]
            dfs.append(run(tasks, OUT_DIR + f"{CASE['name']}_sf_rec_all.csv", a.n_processes))
        if 'e_sf' in a.fronts:
            # max SF per sample from the sf_rec front of this case (else a probe file), to skip unreachable SF levels
            sources = [OUT_DIR + f"{CASE['name']}_sf_rec_all.csv", OUT_DIR + f"{CASE['name']}_probe_all.csv"]
            ref = next((pd.read_csv(p) for p in sources if os.path.exists(p)), None)
            tasks = []
            for k in samples:
                for j, f in enumerate(E_RECOVERY_FLOORS):
                    sf_max = np.inf
                    if ref is not None:
                        pr = ref[(ref['sample_idx'] == k) & (ref['status'] == 'optimal') & (ref['level'] >= f - 1e-9)]
                        if len(pr):
                            sf_max = float(pr['separation_factor'].max())
                    tasks += [(k, 'e_sf', s, f, 1000 * k + 100 + 20 * j + i) for i, s in enumerate(SF_LEVELS)
                              if s <= PRUNE_FACTOR * sf_max]
            dfs.append(run(tasks, OUT_DIR + f"{CASE['name']}_e_sf_all.csv", a.n_processes))
            export_fronts(dfs[-1])
        if len(dfs) > 1:
            df = pd.concat(dfs, ignore_index=True)
            df.to_csv(OUT_DIR + f"{CASE['name']}_{tag}_all.csv", index=False)
            print('Saved', OUT_DIR + f"{CASE['name']}_{tag}_all.csv")
