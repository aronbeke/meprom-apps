# Methods notes

Implementation notes for the appdata pipeline: rejection uncertainty, membrane selection, TEA feasibility,
reporting conventions, optimization screening and figures. Units of the stored results: see units.md.
The order of the steps and the commands are in the README.

## Rejection uncertainty and membrane selection

Implemented in appdata_tea_input_generator.py. The error model comes from appdata_rejection_error_model.py.
The membrane-selection sensitivity check is in appdata_membrane_selection_sensitivity.py.

### Why the ensemble spread is not used
The rejections are predicted by the 5 cross-validation fold models of mcmpnn_v103 (rejection_model_train.py, trained on NF10K).
The spread of these 5 models is far narrower than their actual error. On the NF10K test set, the median ensemble SD
is 0.03 against an RMSE of 0.14, and only 38 % of the errors fall within +-1 ensemble SD (68 % expected). The
previous method (Gaussian on the 5 fold predictions) therefore underestimated the uncertainty. It also clipped
samples at R = 1, which put about 5 % of all samples at exactly R = 1 (infinite selectivity).

### Uncertainty quantification (prediction error)
- Prediction: the ensemble mean of the 5 fold models.
- Error data: 6205 held-out NF10K records. For each of the 5894 validation records of the CV folds, the error is
  that of the fold model that did not train on it (out-of-fold); for the 311 test records, that of the ensemble
  mean. Only NF10K records are used.
- The error depends on the predicted rejection, so it is binned by predicted R: <= 0.9, 0.9-0.95, > 0.95.
- The errors are heavy-tailed: mostly small, with a few large misses (above R = 0.95, 69 % are within +-0.02).
  The RMSE is dominated by the large misses, so sigma = MAE * sqrt(pi/2) is used (the Gaussian-equivalent of
  the MAE): sigma = 0.118 / 0.060 / 0.033.
  - With this sigma, the sampled rejections reproduce the mean of the measured rejections in every bin (0.409 /
    0.914 / 0.962 vs 0.411 / 0.919 / 0.969).
  - With sigma = RMSE (0.141 / 0.098 / 0.080; REJECTION_SIGMA = 'rmse'), high rejections are shifted well below
    the measured values (bin > 0.95: sampled mean 0.929).
  - The script prints this calibration check.
- The errors include the experimental scatter of NF10K: replicate measurements under identical conditions differ by
  a pooled SD of 0.12. The uncertainty therefore covers batch-to-batch and operating variation, not only model error.

### Sampling strategy
- True rejection ~ N(prediction, sigma(prediction)), truncated at R_max = 0.999: the true rejection cannot exceed 1,
  and nothing piles up at R = 1. Near the upper bound, the truncation lowers the sample mean slightly.
- Correlated draws through a Gaussian copula: correlated standard normals z are mapped to the truncated normals by
  the inverse CDF.
- The same sampling is used for the 5 replicates per pair (TEA inputs) and for the membrane-selection Monte Carlo
  (N_MC_MEMBRANE = 10 000 draws).
- Previous method, kept as an option: --rejection-uncertainty ensemble.

### Error correlation
Factor model for solute s on membrane m: z[s, m] = sqrt(rho_m) a[s] + sqrt(rho) b[m] + sqrt(1 - rho - rho_m) e[s, m].
This gives the following correlations:

| Pair of draws | Correlation | Source |
|---|---|---|
| two solutes on the same membrane | rho = 0.5 (REJECTION_RHO, --rho) | assumption |
| the same solute on two membranes | rho_m = 0.06 (REJECTION_RHO_MEMBRANES, --rho-membranes) | NF10K estimate |
| different solutes on different membranes | 0 | |

- rho: batch-to-batch and operating variation of a membrane shift the rejections of all solutes in the same
  direction. NF10K has no batch information, so rho cannot be estimated from the data; 0.5 assumes equal shares of
  shared (batch) and solute-specific (model) error. A higher rho narrows the selectivity uncertainty, so rho = 0 is
  the conservative case. Sensitivity: see the membrane-selection check below.
- rho_m: solute-specific model error (e.g. a misjudged molecular size) shifts a solute's rejection on every
  membrane. It is estimated as the intraclass correlation of the errors of the same solute and solvent across
  membranes (Gaussian-copula scale; rho_membranes_estimate in the error-model JSON). Different membrane products do
  not share batches, so there is no batch term across membranes.
- The concentration-membrane samples of solute 1 (if it is a different membrane) are correlated with its
  ternary-membrane samples through rho_m.

### Best membrane selection
- Ternary-separation membrane (best_membrane_ternary / membrane), with --membrane-selection recovery (default):
  - Criterion: the highest recovery of the main solute in the ternary NF separation at the target purity
    (--cratio-0 10, --cratio-target 100).
  - Selectivity alone ignores how much product is lost. At the same selectivity, the TEA's NF cascade recovers
    clearly more product on membranes with higher main-solute rejection (e.g. S = 6-7: recovery 0.41 at
    R1 = 0.8-0.9 vs 0.60 at R1 > 0.99). Very high R1 with a small rejection difference needs many stages and can
    be infeasible (20-stage cap).
- NF recovery table:
  - Contents: recovery from the TEA's own ternary NF cascade (model.energetics: retentate cascade if the main
    solute is the better rejected one, permeate cascade otherwise; same feed as the TEA).
  - Grid: 25 x 25 values of -log10(1 - R) per solute (R from -0.58 to 0.999) x 5 values of log10 D (-9.6 to -8.4,
    the appdata range), per solvent, at the median permeance of the solvent's membranes.
  - Reference solute: molar volume 3e-4 m3/mol, solubility not limiting.
  - The parameters with the largest effect are the rejections, the diffusivity (concentration polarization) and
    the target ratio. Solvent and permeance change recovery by about 10 %; molar volume and solubility barely
    matter.
  - Built once per concentration ratio at the start of the generator (all CPU cores; about 28 000 NF simulations):
    results_appdata/membrane_selection/nf_recovery_table_<c0>_to_<ct>.csv. An existing table is reused, never
    rebuilt; delete it to rebuild (required after changing the grid or the NF model).
  - Per pair: linear interpolation in -log10(1 - R) and log10 D. The diffusivity is the geometric mean of the
    two solutes' diffusivities (the table assumes equal diffusivities).
  - Ties (e.g. NF infeasible on every membrane) are broken by selectivity.
- --membrane-selection selectivity: highest ensemble-mean selectivity (previous criterion).
- membrane_selection_confidence: the share of Monte Carlo draws in which the selected membrane is the best one by
  the same criterion. membrane_selection_probabilities holds the share for every membrane.
- Concentration membrane (best_membrane_binary): unchanged, the highest ensemble-mean rejection of the main solute.
- The input files are generated for one ratio; the TEA runs of both ratios read the same input files. Running the
  generator with another ratio overwrites them.

### Commands and outputs
- Error model (only if the rejection model changes; the output JSON is included in this repository):
  python appdata_rejection_error_model.py [--training-dir results_appdata/training/mcmpnn_v103]
  -> data/appdata/rejection_error_model/mcmpnn_v103_error_model.json
- Input generator:
  python appdata_tea_input_generator.py <dset1> <dset2> [--rejection-uncertainty binned|ensemble] [--rho 0.5]
      [--rho-membranes R] [--membrane-selection recovery|selectivity] [--cratio-0 10 --cratio-target 100]
      [--n-processes N]
- Membrane-selection sensitivity to rho (after the input generation, needs the rejection predictions):
  python appdata_membrane_selection_sensitivity.py <dset1> <dset2> [--rhos 0 0.25 0.5 0.75 0.9] [--max-pairs N]
  -> results_appdata/membrane_selection_sensitivity/<dset1>_<dset2>{,_summary}.csv
  Needs the rejection predictions (data/appdata/rejection/output/), which are not part of this repository;
  the results are included. The script is single-threaded (about 0.2 s per pair over all 9 solvents, roughly
  65 min for a ~2900-pair dataset); run the dataset pairs as parallel jobs after building the NF recovery
  table once.
- Rejection-related columns of the TEA input files:
  - solute_rejection_mean_1/2, solute_rejection_binary_mean_1 (ensemble means)
  - rejection_uncertainty, rejection_rho, rejection_rho_membranes
  - membrane_selection_criterion, membrane_selection_cratio
  - expected_nf_recovery (table value for the selected membrane at the ensemble means)
  - best_membrane_selectivity (the most selective membrane, for comparison)
- Changing any of these settings requires re-running the input generator, then the TEA and everything downstream.

## TEA feasibility and validity

- Extraction: max. 20 equilibrium stages per branch (batch and counter-current, extractor/feed = 1 per stage;
  model/energetics.py MAX_EXTRACTION_STAGES); stages per product in ext_stages_A / ext_stages_B.
- Records with solubilities outside 1e-10 to 1e5 mol/m3 get tea_status 'infeasible_input: ...'
  (model/dataset_calculations.py SOLUBILITY_BOUNDS) and are left out of all statistics, the sustainability
  layer, the optimization sampling and the figures (invalid records are not analysed at all).
- Post-processing reads the per-solvent TEA files directly (no aggregated files).

## Feasibility classes and reporting convention
Each valid record falls into one class (model/feasibility.py):

| Class | NF (nf_coupled_energy) | Extraction (ext_evap_energy) | TEA best_ternary |
|---|---|---|---|
| both | feasible | feasible | NF or extraction |
| only_nf | feasible | infeasible | nanofiltration |
| only_ext | infeasible | feasible | extraction |
| infeasible | infeasible | infeasible | none |

- Reductions (energy, GWP, OPEX, TAC, solvent, recovery comparisons, abatement costs) and technology shares are averaged
  over the 'both' records only: they compare the technologies where both are possible.
- The class shares (% of valid records) are reported separately: share_both, share_only_nf, share_only_ext,
  share_infeasible. "Infeasible" shares are reported; invalid records (tea_status != 'ok') are never part of any analysis.
- The previous averages over all valid records (infeasible extraction with a feasible route counted as a 100 %
  reduction, no feasible route as 0 %) are kept in the files with the suffix _all, not plotted:
  - V.uncertainty_statistics / class_statistics: <metric>_all;
  - tea_statistics/statistics_by_*: <column>_all (model.appdata_vis.ternary_statistics; technology counts there are
    over 'both' records, the class counts are both_feasible / only_nf_feasible / only_ext_feasible / infeasible);
  - national mapping: <co2|cost>_reduction_appdata<suffix>_all, V.national_reductions: <co2|cost>_reduction_all;
  - sustainability statistics, country and sensitivity tables: <column>_all.
- The per-record sustainability files carry a 'feasibility' column. Changing the convention requires re-running
  appdata_tea.py --post and appdata_sustainability.py (no TEA re-run).
- Figures: main figures use the 'both' values; the SI shows the only-NF / only-extraction shares in plot F (pie)
  and plot G (markers on the energy-reduction bars), the class breakdown in plot N (b) and infeasible shares in plot J.

Order after a TEA re-run: appdata_tea.py (incl. --post) -> appdata_sustainability.py -> appdata_opti_screening.py
-> figures (statistics caches are rebuilt automatically when a TEA file is newer).

## Optimization screening run time

appdata_opti_screening.py is the expensive step: 1500 records (6 pairs x 50 product-impurity pairs x 5
parameter samples) cost 444 CPU-h with an 1800 s IPOPT cap. 57 % of that went to 281 'tnf_not_converged' records,
which ran three full IPOPT solves each against the 1800 s solver cap and returned nothing.

- Defaults: --ipopt-max-cpu-time 600, --record-time-budget 5400.
  The record budget is soft: past the deadline no further multistart and no further concentration level is
  begun, and the running solve is capped at the time left, so an optimum already found is kept. Records that
  hit it carry opt_time_budget_hit = True; a record that found nothing before the deadline gets opt_status
  'tnf_time_budget'. --record-time-budget 0 restores the unlimited behaviour.
- Partial results: each output file is written incrementally to <name>_opti.partial.csv (every
  --flush-every 5 records and at least every --flush-seconds 300). The final <name>_opti.csv appears only
  once every record of that file is done, and the partial is then removed. Resubmitting the same job
  resumes from the partials; --no-resume rescreens everything. A partial older than its TEA input file is
  discarded automatically, so stale results never mix into a new TEA run.
- Parallel jobs: the FDA pairs (fda:retro fda:fda_i fda:genotoxic) and the USPTO pairs (uspto_p:uspto_i
  uspto_p:uspto_r uspto_p:genotoxic) write disjoint files and can run at the same time (about 11 h and 15 h on
  10 cores each with these settings).

## Figures

```bash
python appdata_figures.py                         # FIGURES / SUFFIX set at the top of appdata_figures.py
python appdata_figures.py main_plot_energy si_plot_h  # whole figures: figure sets (= output folders)
python appdata_figures.py si_j_infeasible main_4*  # single keys, glob patterns
python appdata_figures.py main --suffix _10_to_1000   # main, si, tables, all; -> figures_appdata_10_to_1000/
python appdata_figures.py --list                  # figure sets, keys and descriptions
```

Figure code: appdata_figures_main / _si / _extra / _pareto / _training.py (one registered function per figure
panel); interactive use: appdata_figures.ipynb. appdata_figures.FIGURE_SETS assigns every key to the output folder
of its figure; keys that only print numbers or write tables form the set 'tables'.

Main figures (figures_appdata/main_plot_<name>/):

```
  sampling_and_rejection   rejection drivers, similarity / rejection selectivity bars, top-4 membranes
  technology_selection     technology shares, by similarity level, membrane-selection confidence, decision robustness
  energy                   energy reduction vs similarity, NF / extraction classification, heatmaps, energy demand
  sustainability           OPEX / TAC / GWP reductions per region, decarbonization, abatement cost, maps, ranking
  chemical_categories      impurity / API classes: energy reduction, bubble chart, API substructure classes
  optimization             optimization parity and overview, Pareto fronts and flowsheets of the case study
```

SI figure categories (figures_appdata/si_plot_<letter>/si<letter>_*, keys si_<letter>*; V.SI_CATEGORIES / V.si_path).
Lettered by section of the work; multi-instance figures get their own letter, the single figures of a section share
the last letter of that section:

```
  1 Data, sampling            A sampled solutes per dataset | B chemical space, similarity measures (singles)
  2 Rejection, membranes      C best membrane per pair | D rejection model training / test / hold-out validation |
                              E rejection selectivity frontiers, polarity, membrane selection (singles)
  3 TEA, technology, energy   F technologies vs similarity per pair | G energy reduction per pair | H TEA heatmaps |
                              I solvent exchange | J infeasibility, technology shares, decision robustness (singles)
  4 Sustainability            K GWP per pair | L OPEX per pair | M sustainability heatmaps |
                              N solvent consumption, CAPEX/TAC, abatement, decarbonization, TAC map (singles)
  5 Chemical categories       O impurity classes per solvent per pair | P class bars (singles; si_p_smarts printed)
  6 Optimization, Pareto      Q optimization screening status, Pareto case study sim vs opt (singles)
  7 Miscellaneous             (none at present)
```

Rejection-model data (SI D, appdata_rejection_error_model.py): results_appdata/training/mcmpnn_v103, written by
rejection_model_train.py (per-fold predictions nf10k_processed_mcmpnn_v103.csv, folds/fold_<i>_{train,val,test}.csv,
run config and fold reports).

