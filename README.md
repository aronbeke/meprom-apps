# meprom-apps

Techno-economic and sustainability screening of membrane separations (organic solvent nanofiltration) for
product–impurity separations across application domains.

This codebase complements the manuscript *"Cross-domain discovery of energy-efficient separations through machine
learning and techno-economic optimization"* (under peer review; the DOI will be added on publication). It contains
the code and data to reproduce the analysis of the manuscript **from the techno-economic analysis (TEA) input
samples onwards**, together with the starting datasets and the sampling code that produced those samples.

## What is included

| Stage | Code | Data in this repository | Reproducible here |
|---|---|---|---|
| 1. Datasets and pair sampling | `appdata_data_processor.py`, `scripts_appdata/`, `appdata_match_genotoxic.py`, `appdata_sampler.py`, `appdata_sampler_genotoxic.py` | starting datasets and sampled pairs (`data/appdata/`) | yes |
| 2. Rejection and solubility prediction | rejection model: `rejection_model_train.py`, `rejection_model_predict.py`, `rejection_model/`, `chemprop/`; solubility (SolProp): not included | rejection model: training data (`data/rejection_model/`), trained models (`rejection_model/checkpoints/`); predictions: not included (too large) | rejection: yes; solubility: no |
| 3. TEA input generation (rejection uncertainty, membrane selection) | `appdata_tea_input_generator.py`, `appdata_rejection_error_model.py` | TEA inputs: contained in the TEA results (see below), error model, NF10K training/validation data of the rejection model (`results_appdata/training/`) | needs the stage-2 predictions |
| 4. TEA, statistics, national mapping | `appdata_tea.py`, `unpack_data.py` | **per-record TEA inputs and results** (`results_appdata/tea/`, xz), statistics | **yes, starting point** |
| 5. Sustainability layer | `appdata_sustainability.py` | per-record results (gzip, read directly) and summary tables (`results_appdata/sustainability/`) | yes |
| 6. Optimization screening and Pareto fronts | `appdata_opti_screening.py`, `pareto_optimizer.py` | results (`results_appdata/tea_opti/`, `results_appdata/pareto/`) | yes (expensive) |
| 7. Shape descriptors, national energy savings, figures | `appdata_geo.py`, `appdata_national_energy.py`, `appdata_figures.py` | summary results | yes |
| 8. SI tables and manuscript statistics | `appdata_si_tables.py`, `print_appdata_statistics.py` | written to `results_appdata/si_tables/` / printed | yes |

The per-record TEA results of both concentration ratios (`results_appdata/tea/`, ~5 GB unpacked) are included in
compressed form, together with the per-record sustainability results of step 5, so all figures can be drawn
without re-running the TEA or the sustainability layer. Every TEA results file also holds the complete
TEA input of each record: its leading columns (all columns before `concentration_membrane_source`) are the columns
of the TEA input file written by `appdata_tea_input_generator.py` (`data/appdata/tea_samples/`), row by row. The
input files are therefore not stored separately; `python unpack_data.py tea-inputs` writes them from the results to
re-run the TEA. The rejection and solubility predictions are not published here because of their size; the TEA
inputs already contain the sampled rejections and solubilities of every record, so all later steps can be
reproduced without them. The rejection model itself (training data, training and prediction code, the five trained
models) is included, see [Rejection model](#rejection-model).

## Installation

Developed and tested on Linux (x86_64) with [Conda](https://docs.conda.io/en/latest/):

```bash
conda env create -f env/environment.yml
conda activate meprom-apps
```

The environment contains everything for all steps, including the IPOPT solver (conda-forge `ipopt`) used by the
optimization screening and the Pareto fronts.

All scripts are run from the repository root (paths are relative to it).

### Unpack the compressed files

Large CSV files are stored xz-compressed (`*.csv.xz`) to stay below the GitHub file-size limit. Unpack them once
(standard-library Python, the compressed files are kept):

```bash
python unpack_data.py              # inputs and TEA results (~5.3 GB): everything for steps 5-7
python unpack_data.py tea          # only the TEA results (results_appdata/tea/, ~5 GB)
python unpack_data.py inputs       # only the large dataset files in data/appdata/ (~0.3 GB, for steps 1 and 3)
python unpack_data.py tea-inputs   # TEA input files extracted from the TEA results (~1.7 GB, only to re-run step 4)
```

`tea` unpacks `results_appdata/tea/` (252 files: 14 pairs × 9 solvents × 2 concentration ratios); `inputs` unpacks
`data/appdata/matching_catalyst/uspto_p_catalyst_samples*.csv` and
`data/appdata/solute_solvent_combinations/coconut_solute_solvent_combinations.csv`; `tea-inputs` writes
`data/appdata/tea_samples/<dset1>_<dset2>_<solvent>.csv` (126 files) from the input columns of the `_10_to_100`
results (the inputs of both concentration ratios are identical) and needs no prior `tea` unpacking.

## Reproducing the results

### Step 4 – TEA (starting point)

The results of this step are included (`python unpack_data.py tea`). To reproduce them, extract the TEA inputs from
the results and re-run the TEA:

```bash
python unpack_data.py tea-inputs                                              # -> data/appdata/tea_samples/
python appdata_tea.py all <n_processes> --cratio-0 10 --cratio-target 100     # TEA of all 14 pairs + post-processing
python appdata_tea.py all <n_processes> --cratio-0 10 --cratio-target 1000    # second concentration ratio (SI)
```

- One pair at a time: `python appdata_tea.py <dset1> <dset2> -n <n_processes>`, then `python appdata_tea.py --post`.
- Output: `results_appdata/tea/<dset1>_<dset2>_<solvent>_<c0>_to_<ct>_results.csv`, statistics in
  `results_appdata/tea_statistics/`, national GWP and cost reductions in
  `results_appdata/technoeconomic_results_by_country_<c0>_to_<ct>.csv`.
- Run time: ~1.6 million records per concentration ratio, roughly 15 h on 8 cores (extrapolated from a subset).
- Re-running overwrites `results_appdata/tea/*.csv`; the included `.csv.xz` files stay unchanged as the reference.
  A re-run from the extracted inputs reproduces the included results to within the solver tolerance (relative
  differences ≤ 3 × 10⁻⁸ in a test on 360 records; all technology choices and feasibility labels identical).
- The TEA input files hold 5 parameter samples (`sample_idx`) of every product–impurity pair (`pair_idx`) per
  solvent; every reported metric is computed per sample and given as mean ± SD over the samples.

### Step 5 – Sustainability

```bash
python appdata_sustainability.py all <n_processes> --cratio-0 10 --cratio-target 100
```

CAPEX, total annualized cost, CO2 abatement cost and grid-decarbonization scenarios; inputs in
`data/appdata/sustainability/`, methodology and data sources in `model/sustainability_tea_methodology.md`.
The per-record results (`results_appdata/sustainability/<dset1>_<dset2>_<solvent>_<c0>_to_<ct>_sustainability.csv.gz`,
both concentration ratios) are included and read in gzip form; re-running this step overwrites them.

### Step 6 – Optimization screening and Pareto fronts (optional, expensive)

```bash
python appdata_opti_screening.py --help        # superstructure optimization of sampled TEA records (pyomo + IPOPT)
python pareto_optimizer.py run -n <n_processes>  # Pareto fronts of the case study
```

The screening of 1,500 records takes roughly 260 CPU hours with the default settings; its results are included in
`results_appdata/tea_opti/` and `results_appdata/pareto/`, so the figures can be drawn without re-running it.
Run-time settings and resume behaviour: `docs/methods_notes.md`.

### Step 7 – Descriptors, national energy savings and figures

```bash
python appdata_geo.py                       # 3D shape descriptors and shape distances of the sampled pairs
python appdata_national_energy.py           # national energy savings (Supplementary Methods)
python appdata_figures.py --list            # figure sets (one per manuscript / SI figure), keys and descriptions
python appdata_figures.py main si           # all main-text and SI figures -> figures_appdata/
python appdata_figures.py main_plot_energy  # one figure (all its panels); SI figures: si_plot_a ... si_plot_q
python appdata_figures.py si --suffix _10_to_1000
python appdata_si_tables.py                 # SI tables (CSV) -> results_appdata/si_tables/
python print_appdata_statistics.py          # statistics quoted in the manuscript and SI (--fast: skip full-record sections)
```

Figures are grouped by their output folder (`figures_appdata/main_plot_<name>/`, `figures_appdata/si_plot_<letter>/`)
in `FIGURE_SETS` of `appdata_figures.py`; keys that only print numbers or tables form the set `tables`. The
figures need the unpacked TEA results (`python unpack_data.py tea`); the per-record sustainability results they
also use are included. `appdata_figures.ipynb` runs the same figures interactively. The case studies of the API panel are described in `docs/reports.md`.

Order after a TEA re-run: `appdata_tea.py` → `appdata_sustainability.py` → `appdata_opti_screening.py` →
figures (statistics caches in `results_appdata/tea_statistics/` are rebuilt automatically when a TEA file is newer).

### Steps 1 and 3 – sampling and TEA inputs (for reference)

These steps produced the files that are included; re-running them is not needed to reproduce the results.

```bash
python scripts_appdata/appdata_process_retro_uspto.py   # USPTO-50k reactant–product pairs
python scripts_appdata/appdata_process_impurities.py    # predicted-impurity pairs
python scripts_appdata/appdata_match_catalyst.py        # catalyst matching (Mannich organocatalysts)
python appdata_data_processor.py                        # extended genotoxin list (curated list + Ames positives)
python appdata_match_genotoxic.py                       # genotoxic impurity matching
python appdata_sampler.py                               # pair sampling for all application cases
python appdata_sampler_genotoxic.py                     # reproducible re-sampling of the genotoxic cases only
# stage 2: rejection prediction with rejection_model_predict.py (see Rejection model); solubility prediction
#          (SolProp) is not part of this repository
python appdata_tea_input_generator.py <dset1> <dset2> --cratio-0 10 --cratio-target 100
```

`appdata_tea_input_generator.py` needs the rejection and solubility predictions of stage 2. The rejection error
model it uses (`data/appdata/rejection_error_model/`) is derived from held-out NF10K predictions by
`appdata_rejection_error_model.py`; these NF10K data are in `results_appdata/training/mcmpnn_v103/`.

## Rejection model

The solute rejections are predicted by a multicomponent message-passing neural network (Chemprop 2.0.5; solute and
solvent graphs, membrane, solvent and operating-condition features), trained on NF10K as an ensemble of five
cross-validation models (`mcmpnn_v103`). It has its own environment; Chemprop is included as source (`chemprop/`,
MIT License, see `chemprop/NOTICE.md`) and is not installed:

```bash
conda env create -f env/rejection_model.yml
conda activate meprom-rejection
```

Prediction with the five trained models (`rejection_model/checkpoints/`, listed in
`results_appdata/training/mcmpnn_v103/mcmpnn_v103_best_models.json`):

```bash
python rejection_model_predict.py <input.csv> <output.csv>
```

The input has one row per record with `solute_smiles`, `solvent`, `membrane`, `pressure` [bar], `temperature` [°C],
`permeance` [L m⁻² h⁻¹ bar⁻¹] and `process_configuration` (`CF` cross-flow, `DE` dead-end); the membranes and
solvents must be in `data/rejection_model/membrane_data.csv` and `solvent_data.csv`. The output holds the prediction
of every fold model (`rejection_mcmpnn_v103_fold<i>`, the columns read by `appdata_tea_input_generator.py` from
`data/appdata/rejection/output/`), their mean and standard deviation. The appdata predictions used 30 bar, 20 °C,
cross-flow and the membrane permeances of `data/appdata/permeance_data.csv`.

Training (settings in `rejection_model/config.json`; training data `data/rejection_model/nf10k_processed.csv`):

```bash
python rejection_model_train.py --check-splits         # compares the splits with the published folds
python rejection_model_train.py [--folds 0 1 2 3 4]     # -> results_appdata/rejection_model_runs/mcmpnn_v103/
python rejection_model_train.py --assemble              # combines the folds trained in separate processes
```

The test set is the 311 `test_standard` records; the remaining records are split into five stratified folds
(rejection deciles, seed 42). Each fold model is trained for up to 500 epochs and the checkpoint with the lowest
weighted validation loss is kept. Training is not bit-reproducible on GPUs;
the splits are. The published run (predictions, splits, reports) is in `results_appdata/training/mcmpnn_v103/`.

## Running on a cluster

`slurm/` contains generic SLURM examples (TEA + sustainability, shape descriptors, optimization screening, Pareto
case study) with the resource settings used for the manuscript. Adapt the partition, time limit and environment
activation to your cluster and submit them from the repository root, e.g. `sbatch slurm/tea.sh`.

## Datasets and application cases

Products (`dset1`) and impurities (`dset2`); 14 pairs, 9 solvents:

| Pair | Products | Impurities |
|---|---|---|
| `fda_genotoxic`, `fda_retro`, `fda_catalyst`, `fda_fda_i` | FDA-approved APIs (`fda`) | genotoxic impurities, retrosynthetic reactants, catalysts, predicted reaction impurities |
| `uspto_p_genotoxic`, `uspto_p_uspto_r`, `uspto_p_catalyst`, `uspto_p_uspto_i` | USPTO-50k products (`uspto_p`) | genotoxic impurities, USPTO reactants, catalysts, predicted reaction impurities |
| `coconut_pollutants`, `coconut_surfs`, `coconut_ppps` | natural products (COCONUT) | micropollutants, surfactants, plant protection products |
| `pigs_pollutants`, `pigs_surfs`, `pigs_ppps` | pigments | micropollutants, surfactants, plant protection products |

Solvents: acetone, acetonitrile, ethanol, methanol, dimethylformamide, ethyl acetate, 2-methyltetrahydrofuran,
toluene, water.

### Data sources

The starting datasets are derived from the following sources:

- **FDA-approved drugs** – active pharmaceutical ingredients (`fda`). U.S. Food and Drug Administration, *Drug
  Approvals and Databases*, https://www.fda.gov/drugs/development-approval-process-drugs/drug-approvals-and-databases
  (accessed 2023-01).
- **USPTO-50k** – reactions from US patents (`data/appdata/uspto50k/`; products `uspto_p`, reactants `uspto_r`).
  Lowe, D. *Chemical reactions from US patents (1976–Sep2016)*, figshare (2016),
  https://figshare.com/articles/dataset/Chemical_reactions_from_US_patents_1976-Sep2016_/5104873
- **COCONUT** (COlleCtion of Open Natural prodUcTs) – natural products (`coconut`). Sorokina, M., Merseburger, P.,
  Rajan, K., Yirik, M. A. & Steinbeck, C. COCONUT online: collection of open natural products database.
  *J. Cheminform.* 13, 2 (2021).
- **Pigments** – organic dyes (`pigs`). National Center for Biotechnology Information, *PubChem Database*,
  https://pubchem.ncbi.nlm.nih.gov (accessed 2023-01).
- **Micropollutants** (`pollutants`). Jin, X., Peldszus, S. & Huck, P. M. Predicting the reaction rate constants of
  micropollutants with hydroxyl radicals in water using QSPR modeling. *Chemosphere* 138, 1–9 (2015).
- **Surfactants** (`surfs`). Qin, S., Jin, T., Van Lehn, R. C. & Zavala, V. M. Predicting critical micelle
  concentrations for surfactants using graph convolutional neural networks. *J. Phys. Chem. B* 125, 10610–10620 (2021).
- **Plant protection products** (`ppps`). Gandy, M. N., Corral, M. G., Mylne, J. S. & Stubbs, K. A. An interactive
  database to explore herbicide physicochemical properties. *Org. Biomol. Chem.* 13, 5586–5590 (2015).
- **Genotoxic impurities** (`genotoxic`) – curated list: Szekely, G., Amores de Sousa, M. C., Gil, M., Castelo
  Ferreira, F. & Heggie, W. Genotoxic impurities in pharmaceutical manufacturing: sources, regulations, and
  mitigation. *Chem. Rev.* 115, 8182–8229 (2015); Kirkland, D. et al. Updated recommended lists of genotoxic and
  non-genotoxic chemicals for assessment of the performance of new or improved genotoxicity tests. *Mutat. Res.
  Genet. Toxicol. Environ. Mutagen.* 795 (2016); Székely, G., Bandarra, J., Heggie, W., Sellergren, B. & Ferreira,
  F. C. Organic solvent nanofiltration: a platform for removal of genotoxins from active pharmaceutical ingredients.
  *J. Membr. Sci.* 381, 21–33 (2011). Extended with the Ames-positive compounds of the **Ames mutagenicity dataset**
  (`data/appdata/external_data/ames_dataset.csv`): Varsou, D.-D., Tsoumanis, A., Afantitis, A. & Melagraki, G.
  *Ames mutagenicity curated dataset – TDC (ChemPharos datasets)*, Zenodo (2026), https://doi.org/10.5281/zenodo.18937797;
  originally collected by Xu, C. et al. In silico prediction of chemical Ames mutagenicity. *J. Chem. Inf. Model.*
  52, 2840–2847 (2012).
- **Organocatalysts** (`catalyst`) – OSCAR: Gallarati, S. et al. OSCAR: an extensive repository of chemically and
  functionally diverse organocatalysts. *Chem. Sci.* 13, 13782–13794 (2022); complemented with the **Mannich
  organocatalysis dataset** of asymmetric Mannich reactions (`data/appdata/external_data/mannich_dataset.csv`):
  *A curated comprehensive dataset of asymmetric organocatalytic Mannich reactions*,
  https://github.com/chemagents/Mannich-dataset (manuscript in preparation).
- **Retrosynthesis predictions** of the FDA APIs (`data/appdata/retro/`; `retro`), with RDChiral (Coley, C. W.,
  Green, W. H. & Jensen, K. F. *J. Chem. Inf. Model.* 59, 2529–2537 (2019)) and the Datamol reaction templates
  (datamol-io/datamol 0.12.3, 2024), and **predicted reaction impurities** of the FDA and USPTO products
  (`data/appdata/impurities/`; `fda_i`, `uspto_i`), with ASKCOS (Tu, Z. et al. ASKCOS: open-source, data-driven
  synthesis planning. *Acc. Chem. Res.* 58, 1764–1775 (2025)).
- **NF10K** – nanofiltration rejection dataset used to train and validate the rejection model
  (`results_appdata/training/`; www.osndatabase.com). Ignacz, G., Beke, A. K., Toth, V. & Szekely, G. A hybrid
  modelling approach to compare chemical separation technologies in terms of energy consumption and carbon dioxide
  emissions. *Nat. Energy* 10, 308–317 (2025).
- **Solubilities** – SolProp: Vermeire, F. H., Chung, Y. & Green, W. H. Predicting solubility limits of organic
  solutes for a wide range of solvents and temperatures. *J. Am. Chem. Soc.* 144, 10785–10797 (2022).
- Solvent life-cycle data, grid emission scenarios, national energy prices and GWP factors: sources in
  `model/sustainability_tea_methodology.md`; national energy statistics: `results_appdata/national_energy/`

## Repository structure

```
rejection_model_*.py         rejection model: training (5 cross-validation models) and prediction
rejection_model/             rejection-model code (features, splits, MPNN), settings, trained models (checkpoints/)
chemprop/                    Chemprop 2.0.5 source (MIT License; local change in chemprop/NOTICE.md)
appdata_*.py                 pipeline scripts (see above); appdata_vis_common.py: shared figure/statistics helpers
appdata_figures.py(.ipynb)   figure runner (figure sets per manuscript / SI figure), interactive notebook
appdata_figures_*.py         figure modules (main, SI, extra, Pareto, training)
appdata_si_tables.py         SI tables as CSV (membranes, parameters, chemical classes, decision rules, ...)
print_appdata_statistics.py  prints the statistics quoted in the manuscript and SI
unpack_data.py               unpacks the xz-compressed data and results, extracts the TEA inputs from the results
pareto_optimizer.py          Pareto fronts of the TNF superstructure (case study)
scripts_appdata/             dataset preparation (retrosynthesis/USPTO pairs, impurities, catalyst matching)
model/                       TEA (energetics, dataset_calculations), feasibility, CAPEX, sustainability
optimization/                pyomo models of the NF superstructure, initialization, simulation
data/appdata/
  all_unique/                unique solutes per dataset
  external_data/             Ames mutagenicity data, Mannich organocatalyst data
  uspto50k/, retro/          USPTO-50k reactions, retrosynthesis output
  impurities/                predicted reaction impurities (FDA, USPTO)
  matching_genotoxic/, matching_catalyst/   matched product–impurity candidates, organocatalytic retro candidates
  solute_solvent_combinations/              solutes with solvent, solubility and partition data per dataset
  samples/                   sampled product–impurity pairs, unique solutes, similarity thresholds
  tea_samples/               TEA input files (not stored: python unpack_data.py tea-inputs)
  rejection_error_model/     binned rejection error model (JSON)
  sustainability/            solvent LCA data and grid scenarios
  cache/                     solute radius cache of the input generator
  permeance_data.csv, solvents_appcat.csv   membrane permeances and solvent properties
data/rejection_model/        NF10K training data of the rejection model, membrane and solvent features
results_appdata/
  tea/                       per-record TEA inputs and results (xz), both concentration ratios – starting point
  training/                  rejection model: NF10K splits, fold predictions and reports of the published models
  membrane_selection/        NF recovery table used for the membrane selection
  membrane_selection_sensitivity/           sensitivity of the membrane selection to the error correlation
  tea_statistics/            statistics of the TEA results (mean ± SD over the parameter samples)
  sustainability/            per-record sustainability results (gzip), statistics, country and sensitivity tables
  tea_opti/, pareto/         optimization screening, Pareto fronts of the case study
  geo/                       shape descriptors and distances
  national_energy/           national energy savings (CSV + report with sources)
  technoeconomic_results_by_country_*.csv   national energy prices and GWP factors (input) and reductions
docs/methods_notes.md        rejection uncertainty, membrane selection, feasibility classes, run times, figures
docs/reports.md              case studies of the API scaffold panel
slurm/                       generic SLURM job examples
units.md                     units of the stored quantities
```

## License

See `LICENSE`.
