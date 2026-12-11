'''
Pareto-front case study (pareto_optimizer.py outputs).
Converted from the former appdata_visualize_pareto_fronts.ipynb; every figure is a registered function (appdata_figures.py runs them).
'''
import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import contextlib, io
import warnings
from matplotlib.patches import FancyArrowPatch, Rectangle
import optimization.nf_simulation
import pareto_optimizer as PO
import matplotlib.cm as cm
import matplotlib as mpl
from scipy.interpolate import interp1d
import appdata_vis_common as V

TEA_SUFFIX = V.TEA_SUFFIX  # set by appdata_figures.run


OI = V.OKABE_ITO

# Case study
CASE = dict(dset1='fda', dset2='retro', solvent='Acetonitrile', pair_idx=1953, name='ospemifene_bromophenoxyethanol')
PARETO_DIR = 'results_appdata/pareto/'
FRONTS_FILE = PARETO_DIR + CASE['name'] + '_sf_rec_e_sf_all.csv'
SF_TARGET = 10
DESIGN_RECOVERY_FLOOR = 0.0   # design shown as flowsheet: min energy at SF >= SF_TARGET (e_sf front, no recovery floor)
DRAW_SAMPLE = None            # parameter sample drawn as flowsheet; None: the one closest to the median energy


def case_data():
    '''TEA records and optimization screening results of the case pair, and the optimal Pareto-front points.'''
    tea = V.load_tea(CASE['dset1'], CASE['dset2'], CASE['solvent'], TEA_SUFFIX)
    case = tea[tea['pair_idx'] == CASE['pair_idx']].sort_values('sample_idx')
    opti = V.read_tea(V.opti_path(CASE['dset1'], CASE['dset2'], CASE['solvent'], TEA_SUFFIX))
    case_opt = opti[opti['pair_idx'] == CASE['pair_idx']].sort_values('sample_idx')
    fronts = pd.read_csv(FRONTS_FILE)
    ok = fronts[fronts['status'] == 'optimal']
    return case, case_opt, fronts, ok


@V.figure('pareto_case_inputs', 'Case study inputs (printed; writes <case>_tea_inputs.csv)')
def pareto_case_inputs():
    '''Case study inputs (printed; writes <case>_tea_inputs.csv) [notebook cell 1]'''
    case, case_opt, fronts, ok = case_data()
    print('Product :', case['solute_smiles_1'].iloc[0])
    print('Impurity:', case['solute_smiles_2'].iloc[0])
    print(case[['sample_idx', 'membrane', 'solute_rejection_1', 'solute_rejection_2', 'nf_evap_no_stages', 'nf_ternary_energy',
                'nf_evap_recovery', 'ext_coupled_energy', 'best_ternary']].to_string(index=False))
    print(case_opt[['sample_idx', 'opt_status', 'opt_nf_ternary_energy', 'opt_nf_ternary_recovery',
                    'opt_nf_ternary_n_stages_active', 'opt_best_ternary']].to_string(index=False))
    print('\nSolved problems:', fronts.groupby(['kind', 'status']).size().to_dict())
    case.to_csv(PARETO_DIR + CASE['name'] + '_tea_inputs.csv', index=False)


@V.figure('pareto_fronts', 'Pareto fronts of the case study')
def pareto_fronts():
    '''Pareto fronts of the case study [notebook cell 2]'''
    case, case_opt, fronts, ok = case_data()
    # --- Fronts -------------------------------------------------------------------------------------------
    sample_colors = dict(zip(case['sample_idx'], V.categorical(len(case))))
    SAMPLE_KW = dict(lw=0.9, alpha=0.7, marker='o', ms=1.5)  # sample fronts (both Pareto panels; median: ms 2.5)
    MEDIAN_KW = dict(ms=2.5, lw=1.2, color='k', label='Median over samples')
    # manual layout (cm): rejections (narrow) | e_sf front | sf_rec front; 12 cm wide in total, equal Pareto panels
    left, rej_w, gap, par_w, right = 0.95, 1.5, 1.15, 3.5, 0.25
    bottom, ph, top = 0.8, 3.6, 0.15
    W, H = left + rej_w + 2 * gap + 2 * par_w + right, bottom + ph + top
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    x0 = [left, left + rej_w + gap, left + rej_w + 2 * gap + par_w]
    axes = [fig.add_axes([x / W, bottom / H, w / W, ph / H]) for x, w in zip(x0, [rej_w, par_w, par_w])]

    # (a) predicted rejections per sample
    ax = axes[0]
    for xpos, col in [(0.2, 'solute_rejection_1'), (0.8, 'solute_rejection_2')]:
        ax.scatter(np.full(len(case), xpos), case[col], color=[sample_colors[k] for k in case['sample_idx']], s=8)
        ax.scatter(xpos, case[col].mean(), color='k', s=16, marker='_')
    ax.set_xticks([0.2, 0.8], labels=['Product', 'Impurity'])
    ax.set_xlim(0, 1); ax.set_ylim(min(0.6, np.floor(10 * case[['solute_rejection_1', 'solute_rejection_2']].min().min()) / 10), 1)
    ax.set_ylabel('Rejection (–)')

    # (b) min molar energy vs SF (no recovery floor): thin lines per sample, median over samples
    ax = axes[1]
    esf = ok[ok['kind'] == 'e_sf']
    for k, gk in esf.groupby('sample_idx'):
        gk = gk.sort_values('level')
        ax.plot(gk['separation_factor'], gk['molar_energy'], '-', color=sample_colors[k], **SAMPLE_KW)
    med = esf.groupby('level').agg(sf=('separation_factor', 'median'), e=('molar_energy', 'median'), n=('sample_idx', 'size'))
    med = med[med['n'] >= 3]   # median only where >= 3 of the 5 samples are feasible
    ax.plot(med['sf'], med['e'], 'o-', **MEDIAN_KW)
    ax.scatter(np.full(len(case), SF_TARGET), case['nf_ternary_energy'], marker='s', s=8, facecolors='none',
               edgecolors='k', linewidths=0.5, zorder=5, label='TEA design (series)')
    if len(case_opt):   # the pair is not necessarily part of the opti screening subset
        ax.scatter(np.full(len(case_opt), SF_TARGET), case_opt['opt_nf_ternary_energy'], marker='D', s=6,
                   color=OI['vermillion'], zorder=5, label='Screening optimum')
    ax.axvline(SF_TARGET, color='0.6', ls=':', lw=0.6)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Separation factor (–)')
    ax.set_ylabel('Ternary NF molar energy (J mol$^{-1}$)')
    ax.legend(frameon=False, loc='lower right', handlelength=1.5)

    # (c) max SF vs recovery: thin lines per sample (same style as (b)), TEA design recoveries at the target SF
    ax = axes[2]
    sfr = ok[ok['kind'] == 'sf_rec']
    for k, gk in sfr.groupby('sample_idx'):
        gk = gk.sort_values('level')
        ax.plot(gk['recovery'], gk['separation_factor'], '-', color=sample_colors[k], label=f'Sample {k}', **SAMPLE_KW)
    # TEA design (series) at the target SF: its recoveries, same marker as in (b)
    ax.scatter(case['nf_evap_recovery'], np.full(len(case), SF_TARGET), marker='s', s=8, facecolors='none',
               edgecolors='k', linewidths=0.5, zorder=5)
    ax.axhline(SF_TARGET, color='0.6', ls=':', lw=0.6)
    # exotic configuration (pareto_flowsheet_exotic): highlighted operating point
    ex = sfr[np.isclose(sfr['level'], EXOTIC['level']) & (sfr['sample_idx'] == EXOTIC['sample_idx'])]
    ax.scatter(ex['recovery'], ex['separation_factor'], s=28, facecolors='none', edgecolors='k', linewidths=0.7, zorder=6)
    ax.set_yscale('log')
    ax.set_xlabel('Product recovery (–)')
    ax.set_ylabel('Maximum separation factor (–)')
    ax.legend(frameon=False, loc='lower left', handlelength=1.5, labelspacing=0.2)
    V.savefig(fig, f'{V.FIG_DIR}main_plot_optimization/pareto_' + CASE['name'], dpi=600)
    V.show()
    at_target = esf[np.isclose(esf['level'], SF_TARGET)]
    print(f'SF >= {SF_TARGET}: feasible in {len(at_target)}/5 samples, energy '
          f'{V.pm(at_target.molar_energy.mean(), at_target.molar_energy.std(ddof=1), "{:.3g}")} J/mol, recovery '
          f'{at_target.recovery.min():.2f}-{at_target.recovery.max():.2f}')
    print('Recovery along the e_sf fronts:', esf.groupby('level')['recovery'].agg(['min', 'median', 'max']).round(2).to_dict('index'))


def simulate_record(d, case):
    """Stage flows / concentrations / pressures of a stored design (simulation units: m3/h, Pa, mol/m3), re-simulated
    warm-started from its stored stream table (stage_streams) with the validation tolerance of pareto_optimizer."""
    import appdata_opti_screening as scr
    args = PO.screening_args()
    row = case[case['sample_idx'] == d['sample_idx']].iloc[0]
    prob = PO.problem(row, args)
    pm, pm_sim = scr.build_pm(prob['row'], [0, 1], prob['c_feed'], prob['F_feed'] * scr.H, prob['F_dil_max'] * scr.H,
                              PO.N_STAGES, 'retentate', args)
    pp = PO.stored_process_parameters(d)
    pp = {k: (np.where(np.abs(v) < 1e-6, 0.0, np.clip(v, 0, None)) if isinstance(v, np.ndarray) else v)
          for k, v in pp.items()}
    warm = ast.literal_eval(d['stage_streams']) if isinstance(d.get('stage_streams'), str) else None
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        nf = optimization.nf_simulation.NFSystem(pm_sim, pp)
        nf.simulate(epsilon=PO.SIM_EPSILON, max_iter=PO.SIM_MAX_ITER, warm_start=warm)
        desc, stages = nf.compute_descriptors()
    return pm_sim, pp, desc, [s.simulation for s in stages]


@V.figure('pareto_design', 'Selected design: re-simulation and structural features (printed)')
def pareto_design():
    '''Selected design: re-simulation and structural features (printed) [notebook cell 4];
    returns the drawn design (pick, pm_sim, pp, desc, st).'''
    case, case_opt, fronts, ok = case_data()
    esf = ok[ok['kind'] == 'e_sf']
    designs = esf[np.isclose(esf['level'], SF_TARGET) & np.isclose(esf['recovery_floor'], DESIGN_RECOVERY_FLOOR)].copy()
    assert len(designs), 'no design at the target'
    P = lambda s: np.array(ast.literal_eval(s))

    def features(d, tol=1e-3):
        L, Pi, dn, f = P(d['LambdaNorm']), P(d['PiNorm']), P(d['dNorm']), P(d['fNorm'])
        n = len(f)
        out = []
        if (f > tol).sum() > 1:
            out.append('split feed to stages ' + ', '.join(str(i + 1) for i in np.where(f > tol)[0]))
        if (dn > tol).any():
            out.append('dilution into stage ' + ', '.join(str(i + 1) for i in np.where(dn > tol)[0]))
        for name, M in [('retentate', L), ('permeate', Pi)]:
            for i in range(n):
                for j in range(n):
                    if M[i, j] > tol:
                        kind = 'recycle' if j < i else ('forward (skips a stage)' if j > i + 1 else 'forward')
                        out.append(f'{name} {i + 1}→{j + 1} {100 * M[i, j]:.0f} % ({kind})')
        return out

    for _, d in designs.sort_values('sample_idx').iterrows():
        print(f"sample {d.sample_idx}: E {d.molar_energy:.3g} J/mol, recovery {d.recovery:.3f}, SF {d.separation_factor:.2f}, "
              f"dilution {d.dilution_flow * 3.6e6:.1f} L/h, solvent {1e3 * d.solvent_consumption:.1f} L/mol")
        for f in features(d):
            print('   ', f)

    pick = (designs[designs['sample_idx'] == DRAW_SAMPLE].iloc[0] if DRAW_SAMPLE is not None else
            designs.iloc[(designs['molar_energy'] - designs['molar_energy'].median()).abs().argsort().iloc[0]])
    pm_sim, pp, desc, st = simulate_record(pick, case)
    print(f"\nDrawn: sample {pick.sample_idx}; re-simulated SF {desc['retentate_separation_factor'][0, 1]:.2f}, "
          f"recovery {desc['retentate_recovery'][0]:.3f}")
    return pick, pm_sim, pp, desc, st


def draw_flowsheet(pp, st, pm_sim, title, tol=1e-3):
    n = len(st)
    to_lh = 1e3  # m3/h -> L/h
    L, Pi, dn, f = pp['LambdaNorm_mx'], pp['PiNorm_mx'], pp['dNorm_vector'], pp['fNorm_vector']
    active = [s['F0'] > tol * pm_sim['F_feed'] for s in st]
    xs = {i: 3.2 * i for i in range(n)}
    w, h = 1.6, 1.0
    fig, ax = plt.subplots(figsize=(17 / 2.54, 8 / 2.54))
    arrow = lambda a, b, color, rad=0.0, lw=0.8, ls='-': ax.add_patch(FancyArrowPatch(
        a, b, connectionstyle=f'arc3,rad={rad}', arrowstyle='-|>', mutation_scale=6, lw=lw, color=color, ls=ls))
    lab = lambda x, y, s, color='k': ax.text(x, y, s, fontsize=4.5, ha='center', va='center', color=color,
                                              bbox=dict(fc='w', ec='none', pad=0.3, alpha=0.8))
    # stages
    for i in range(n):
        x = xs[i]
        ax.add_patch(Rectangle((x, 0), w, h, fc='w' if active[i] else '0.9', ec='k', lw=0.8))
        ax.plot([x, x + w], [0, h], color=V.TECH_COLORS['nanofiltration'], lw=0.8)  # membrane
        ax.text(x + w / 2, h + 0.12, f'Stage {i + 1}', fontsize=5.5, ha='center', va='bottom', weight='bold')
        if active[i]:
            ax.text(x + w / 2, -0.12, f"{max(st[i]['p0'], 0) / 1e5:.1f} / {max(st[i]['pp'], 0) / 1e5:.1f} bar", fontsize=4.5,
                    ha='center', va='top')
    # feed (split)
    F = pm_sim['F_feed']
    for i in range(n):
        if f[i] > tol:
            arrow((xs[i] - 1.3, 0.75), (xs[i], 0.75), 'k', rad=0.0)
            lab(xs[i] - 0.65, 0.75, f'F {f[i] * F * to_lh:.0f}')
    # dilution
    for i in range(n):
        if dn[i] > tol:
            arrow((xs[i] + 0.4, h + 1.2), (xs[i] + 0.4, h), OI['bluish_green'])
            lab(xs[i] + 0.4, h + 0.95, f'D {dn[i] * pm_sim["F_dil_feed"] * to_lh:.0f}', OI['bluish_green'])
    # retentate routing (above) and permeate routing (below)
    for M, side, color, key in [(L, 1, OI['orange'], 'Fr'), (Pi, -1, OI['sky_blue'], 'Fp')]:
        for i in range(n):
            for j in range(n):
                if M[i, j] > tol:
                    y0 = h * 0.8 if side > 0 else h * 0.2
                    a = (xs[i] + w, y0)
                    b = (xs[j], y0 + 0.05 * side)
                    rad = -0.5 * side if j > i else 0.6 * side
                    arrow(a, b, color, rad=rad)
                    xm = (a[0] + b[0]) / 2
                    ym = y0 + side * (0.35 + 0.25 * abs(j - i)) * (1 if j > i else 1.6)
                    lab(xm, ym, f'{M[i, j] * st[i][key] * to_lh:.0f}', color)
    # outlets: retentate product (top line) and permeate (bottom line)
    ytop, ybot = h + 2.0, -1.6
    for i in range(n):
        r_out = st[i]['Fr'] * (1 - L[i].sum())
        p_out = st[i]['Fp'] * (1 - Pi[i].sum())
        if active[i] and r_out > tol * F:
            arrow((xs[i] + w, h * 0.9), (xs[i] + w + 0.5, ytop), OI['orange'], rad=0.2, lw=1.2)
            lab(xs[i] + w + 0.35, (h + ytop) / 2 + 0.3, f'R {r_out * to_lh:.0f}', OI['orange'])
        if active[i] and p_out > tol * F:
            arrow((xs[i] + w / 2, 0), (xs[i] + w / 2 + 0.3, ybot), OI['sky_blue'], rad=-0.2, lw=1.2)
            lab(xs[i] + w / 2 + 0.6, ybot / 2 - 0.2, f'P {p_out * to_lh:.0f}', OI['sky_blue'])
    ax.plot([xs[0] - 1.3, xs[n - 1] + w + 1], [ytop, ytop], color=OI['orange'], lw=1.5)
    ax.text(xs[n - 1] + w + 1.05, ytop, 'Product (retentate)', fontsize=5, va='center')
    ax.plot([xs[0] - 1.3, xs[n - 1] + w + 1], [ybot, ybot], color=OI['sky_blue'], lw=1.5)
    ax.text(xs[n - 1] + w + 1.05, ybot, 'Permeate (impurity)', fontsize=5, va='center')
    ax.set_xlim(xs[0] - 1.6, xs[n - 1] + w + 3.2)
    ax.set_ylim(ybot - 0.5, ytop + 0.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=6)
    return fig


@V.figure('pareto_flowsheet', 'Flowsheet of the selected design')
def pareto_flowsheet():
    '''Flowsheet of the selected design [notebook cell 5]'''
    pick, pm_sim, pp, desc, st = pareto_design()

    fig = draw_flowsheet(pp, st, pm_sim,
                         f"Sample {pick.sample_idx}: SF {pick.separation_factor:.1f}, recovery {pick.recovery:.2f}, "
                         f"{pick.molar_energy / 1e3:.0f} kJ mol$^{{-1}}$ (flows in L h$^{{-1}}$)")
    V.savefig(fig, f'{V.FIG_DIR}main_plot_optimization/flowsheet_' + CASE['name'])
    V.show()


# Exotic configuration: max SF at a low recovery level (sf_rec front), drawn for one parameter sample
EXOTIC = dict(kind='sf_rec', level=0.3, sample_idx=4)


@V.figure('pareto_flowsheet_exotic', 'Flowsheet of an exotic design (low recovery, high SF; sf_rec front)')
def pareto_flowsheet_exotic():
    case, case_opt, fronts, ok = case_data()
    sel = ok[(ok['kind'] == EXOTIC['kind']) & np.isclose(ok['level'], EXOTIC['level'])
             & (ok['sample_idx'] == EXOTIC['sample_idx'])]
    assert len(sel), f'no optimal design for {EXOTIC}'
    d = sel.iloc[0]
    pm_sim, pp, desc, st = simulate_record(d, case)
    print(f"sample {d.sample_idx} {d.kind} level {d.level}: SF {d.separation_factor:.2f} (re-simulated "
          f"{desc['retentate_separation_factor'][0, 1]:.2f}), recovery {d.recovery:.3f}, E {d.molar_energy:.3g} J/mol, "
          f"stage cuts {[round(s['Fp'] / s['F0'], 2) if s['F0'] > 0 else 0 for s in st]}")
    fig = draw_flowsheet(pp, st, pm_sim,
                         f"Sample {d.sample_idx}: SF {d.separation_factor:.1f}, recovery {d.recovery:.2f}, "
                         f"{d.molar_energy / 1e3:.0f} kJ mol$^{{-1}}$ (flows in L h$^{{-1}}$)")
    V.savefig(fig, f'{V.FIG_DIR}main_plot_optimization/flowsheet_exotic_' + CASE['name'])
    V.show()


@V.figure('si_q_pareto_sim_vs_opt', 'PLOT Q: Pareto case study, optimizer (IPOPT) vs simulated performance of the Pareto solutions')
def pareto_sim_vs_opt():
    '''
    Validation of the equation-oriented optimization model (IPOPT) against the sequential-modular simulator
    (optimization.nf_simulation): every optimal solution of the case-study fronts is simulated with the optimized
    design during the run (pareto_optimizer.solve_problem: sim_separation_factor, sim_energy and, for runs since
    2026-11-30, sim_recovery). a: separation factor, b: molar energy (optimizer vs simulation, parity),
    c: relative deviation.
    '''
    fronts = pd.read_csv(FRONTS_FILE)
    d = fronts[(fronts['status'] == 'optimal') & (fronts['sim_valid'] == 1)].copy()
    pairs = [('separation_factor', 'sim_separation_factor', 'Separation factor (–)', 'SF'),
             ('molar_energy', 'sim_energy', 'Molar energy (J mol$^{-1}$)', 'Energy')]
    if 'sim_recovery' in d:
        pairs.append(('recovery', 'sim_recovery', 'Product recovery (–)', 'Recovery'))
    else:
        print('sim_recovery not in the run output (runs before 2026-11-30): recovery not validated')
    KINDS = {'sf_rec': ('Max. SF at recovery level', OI['blue']), 'e_sf': ('Min. energy at SF level', OI['orange'])}

    fig, axes = plt.subplots(1, 3, figsize=(18 / 2.54, 6 / 2.54), gridspec_kw={'width_ratios': [1, 1, 0.8]})
    for ax, (opt, sim, label, _) in zip(axes[:2], pairs[:2]):
        # axis range from the optimizer values (x 3 margin); simulated values beyond it (simulation failed to
        # reproduce the design, e.g. vanishing product flow) drawn as triangles at the edge
        v = d[opt].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        v = v[np.isfinite(v) & (v > 0)]
        lo, hi = v.min() / 3, v.max() * 3
        for kind, (kl, color) in KINDS.items():
            g = d[d['kind'] == kind]
            y = g[sim].astype(float)
            inside = (y >= lo) & (y <= hi)
            ax.scatter(g.loc[inside, opt], y[inside], s=8, color=color, alpha=0.8, label=kl, edgecolors='none')
            out = ~inside & np.isfinite(y)
            if out.any():
                ax.scatter(g.loc[out, opt], np.where(y[out] > hi, hi / 1.15, lo * 1.15), s=14, marker='^',
                           color=color, edgecolors='none')
                print(f'{label}: {int(out.sum())} {kind} solutions off scale '
                      f'(simulation {y[out].min():.3g} to {y[out].max():.3g})')
        ax.plot([lo, hi], [lo, hi], 'k-', lw=0.6)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f'{label}, optimizer')
        ax.set_ylabel(f'{label}, simulation')
    axes[0].legend(fontsize=5, frameon=False)

    ax = axes[2]
    data, labels = [], []
    for opt, sim, _, short in pairs:
        dev = 100 * (d[sim] - d[opt]) / d[opt]
        dev = dev.replace([np.inf, -np.inf], np.nan).dropna()
        data.append(dev)
        labels.append(short)
        print(f"{short:9s} median deviation {np.median(dev):.2f} %, within ±5 %: {100 * (dev.abs() <= 5).mean():.0f} % "
              f"of {len(dev)} solutions, 5-95 % [{np.percentile(dev, 5):.1f}, {np.percentile(dev, 95):.1f}] %")
    ax.boxplot(data, widths=0.5, whis=(5, 95), showfliers=False, medianprops=dict(color='k', lw=0.8),
               boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(1, len(labels) + 1), labels=labels)
    ax.set_ylabel('Simulation − optimizer (% of optimizer)')
    for ax, lab in zip(axes, 'abc'):
        ax.set_title(lab, loc='left', fontweight='bold')
    plt.tight_layout()
    V.savefig(fig, V.si_path('q', 'pareto_sim_vs_opt'))
    plt.close(fig)


