'''
Appdata figures: runs the registered figure functions of the figure modules

    appdata_figures_main.py        main-manuscript panels (keys main_*)
    appdata_figures_si.py          supplementary-information figures (si_*)
    appdata_figures_extra.py       sampling (si_a_sampling), polarity (si_e_polarity), SMARTS counts (si_p_smarts), API classes (main_apis)
    appdata_figures_pareto.py      Pareto-front case study (pareto_*, si_q_pareto_sim_vs_opt)
    appdata_figures_training.py    rejection model training / test / hold-out validation (si_d_*)

The figures of the manuscript are grouped by their output folder in FIGURE_SETS below: six main-text
figures (main_plot_*) and the supplementary figures A-Q (si_plot_a ... si_plot_q). Keys that only print
numbers or write tables are in the set 'tables'.

Select the figures in FIGURES below or on the command line. A selection item is a figure set
('main_plot_energy', 'si_plot_h'), 'main' (all main_plot_* sets), 'si' (all si_plot_* sets), 'tables',
'all', a figure key ('si_j_infeasible') or a glob pattern over the keys ('si_b_*', 'main_4*').

Usage:
    python appdata_figures.py                         # FIGURES / SUFFIX below
    python appdata_figures.py main_plot_energy si_plot_h  # whole figures (all their panels)
    python appdata_figures.py si_j_infeasible main_4*  # single keys / glob patterns
    python appdata_figures.py main --suffix _10_to_1000
    python appdata_figures.py --list                  # figure sets, keys and descriptions

Figures go to figures_appdata/ for the default concentration ratio (V.TEA_SUFFIX = '_10_to_100') and to
figures_appdata<suffix>/ for other ratios (e.g. figures_appdata_10_to_1000/). Statistics caches
(results_appdata/tea_statistics/) are rebuilt automatically when a TEA results file is newer.
From a notebook: import appdata_figures as F; F.run(['si_j_infeasible']).
'''
import os
import sys
import time
import fnmatch
import argparse
import importlib
import traceback

# ---------------------------------------------------------------------------------------------
# Selection (used when no figures are given on the command line)
# ---------------------------------------------------------------------------------------------
FIGURES = ['main', 'si']
SUFFIX = '_10_to_100'   # TEA results: '_10_to_100' or '_10_to_1000' (appdata_tea.py --cratio-0 / --cratio-target)

MODULES = ['appdata_figures_main', 'appdata_figures_si', 'appdata_figures_extra', 'appdata_figures_pareto',
           'appdata_figures_training']

# Figure keys per output folder of figures_appdata/ (= per figure of the manuscript / SI)
FIGURE_SETS = {
    'main_plot_sampling_and_rejection': ['main_2_rejection_drivers', 'main_2_bars', 'main_2_top4'],
    'main_plot_technology_selection': ['main_3_technologies', 'main_3_similarity', 'main_ts_confidence', 'main_robustness'],
    'main_plot_energy': ['main_4_e_red_similarity', 'main_4_classification', 'main_4_avg_e_win', 'main_4_e_demand',
                         'main_4_e_demand_kde'],
    'main_plot_sustainability': ['main_sus_reductions', 'main_sus_decarbonization', 'main_sus_abatement',
                                 'main_56_cost_map', 'main_56_co2_map', 'main_56_heatmaps', 'main_8_ranking'],
    'main_plot_chemical_categories': ['main_classes_energy', 'main_classes_bubble', 'main_apis'],
    'main_plot_optimization': ['main_opti_parity', 'main_opti_overview', 'pareto_fronts', 'pareto_flowsheet',
                               'pareto_flowsheet_exotic'],
    'si_plot_a': ['si_a_sampling'],
    'si_plot_b': ['si_b_npr', 'si_b_geo_tanimoto', 'si_b_medians', 'si_b_geo_mw', 'si_b_pca'],
    'si_plot_c': ['si_c'],
    'si_plot_d': ['si_d_parity', 'si_d_by_membrane', 'si_d_by_solvent', 'si_d_holdout'],
    'si_plot_e': ['si_e_frontiers', 'si_e_frontiers_combined', 'si_e_membrane_confidence', 'si_e_membrane_sensitivity',
                  'si_e_polarity'],
    'si_plot_f': ['si_f'],
    'si_plot_g': ['si_g'],
    'si_plot_h': ['si_h'],
    'si_plot_i': ['si_i'],
    'si_plot_j': ['si_j_infeasible', 'si_j_technology_bars', 'si_j_robustness'],
    'si_plot_k': ['si_k'],
    'si_plot_l': ['si_l'],
    'si_plot_m': ['si_m'],
    'si_plot_n': ['si_n_solvent_tradeoff', 'si_n_abatement', 'si_n_decarbonization', 'si_n_capex_tac', 'si_n_tac_map'],
    'si_plot_o': ['si_o'],
    'si_plot_p': ['si_p_class_bars'],
    'si_plot_q': ['si_q_opti_status', 'si_q_pareto_sim_vs_opt'],
    'tables': ['main_overview', 'main_2_examples', 'main_8_summary', 'si_f_average', 'si_p_smarts',
               'pareto_case_inputs', 'pareto_design'],
}


def load_modules():
    import appdata_vis_common as V
    mods = [importlib.import_module(m) for m in MODULES]
    return V, mods


def select(selection, registry):
    '''Registry keys matching the selection items (figure sets in FIGURE_SETS order, keys in registration order).'''
    unassigned = set(registry) - {k for ks in FIGURE_SETS.values() for k in ks}
    unknown = {k for ks in FIGURE_SETS.values() for k in ks} - set(registry)
    if unassigned or unknown:
        raise KeyError(f'FIGURE_SETS out of sync with the registry: unassigned {sorted(unassigned)}, unknown {sorted(unknown)}')
    keys = list(registry)
    chosen = []
    for item in selection:
        if item == 'all':
            matches = [k for ks in FIGURE_SETS.values() for k in ks]
        elif item in ('main', 'si'):
            matches = [k for name, ks in FIGURE_SETS.items() if name.startswith(item + '_plot_') for k in ks]
        elif item in FIGURE_SETS:
            matches = FIGURE_SETS[item]
        elif item in registry:
            matches = [item]
        else:
            matches = [k for k in keys if fnmatch.fnmatch(k, item)]
        if not matches:
            raise KeyError(f'no figure matches {item!r} (python appdata_figures.py --list)')
        chosen += [k for k in matches if k not in chosen]
    return chosen


def set_suffix(suffix, mods=None):
    '''Concentration ratio of the TEA results used by the figure modules, and the matching output root.'''
    V, mods = load_modules() if mods is None else (sys.modules['appdata_vis_common'], mods)
    for m in mods:
        m.TEA_SUFFIX = suffix
    V.FIG_DIR = V.fig_dir_for(suffix)
    if V.FIG_DIR != V.DEFAULT_FIG_DIR:  # same sub-folders as the default output root
        for root, dirs, _ in os.walk(V.DEFAULT_FIG_DIR):
            for d in dirs:
                os.makedirs(os.path.join(V.FIG_DIR, os.path.relpath(os.path.join(root, d), V.DEFAULT_FIG_DIR)),
                            exist_ok=True)


def run(selection=None, suffix=None, keep_going=True):
    '''Runs the selected figures; returns {key: 'ok' | error message}.'''
    import matplotlib
    import matplotlib.pyplot as plt
    V, mods = load_modules()
    set_suffix(suffix or SUFFIX, mods)
    for folder in V.MAIN_FOLDERS:
        os.makedirs(os.path.join(V.FIG_DIR, folder), exist_ok=True)
    V.apply_style()
    keys = select(selection or FIGURES, V.FIGURE_REGISTRY)
    status = {}
    for k in keys:
        t = time.time()
        print(f'--- {k}: {V.FIGURE_REGISTRY[k]["description"]}', flush=True)
        backend = matplotlib.get_backend()
        matplotlib.rcdefaults()  # every figure starts from the same style (no carry-over between figures)
        matplotlib.use(backend)
        V.apply_style()
        try:
            V.FIGURE_REGISTRY[k]['func']()
            status[k] = 'ok'
            print(f'    ok ({time.time() - t:.0f} s)', flush=True)
        except Exception as e:
            status[k] = f'{type(e).__name__}: {e}'
            print(f'    FAILED: {status[k]}\n' + traceback.format_exc(limit=-3), flush=True)
            if not keep_going:
                raise
        finally:
            if 'inline' not in matplotlib.get_backend().lower():
                plt.close('all')
    failed = [k for k, v in status.items() if v != 'ok']
    print(f'\n{len(keys) - len(failed)} / {len(keys)} figures ok' + (f'; failed: {failed}' if failed else ''))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('figures', nargs='*', help='figure sets, keys or glob patterns (default: FIGURES)')
    parser.add_argument('--suffix', default=None, help=f'TEA results suffix (default: SUFFIX = {SUFFIX!r})')
    parser.add_argument('--list', action='store_true', help='list the figure keys and exit')
    parser.add_argument('--stop-on-error', action='store_true', help='stop at the first failing figure')
    args = parser.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    if args.list:
        V, _ = load_modules()
        select(['all'], V.FIGURE_REGISTRY)  # consistency check of FIGURE_SETS
        for name, ks in FIGURE_SETS.items():
            print(name)
            for k in ks:
                print(f'    {k:28s} {V.FIGURE_REGISTRY[k]["description"]}')
        return
    status = run(args.figures or None, args.suffix, keep_going=not args.stop_on_error)
    sys.exit(1 if any(v != 'ok' for v in status.values()) else 0)


if __name__ == '__main__':
    main()
