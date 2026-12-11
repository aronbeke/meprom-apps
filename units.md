# Units in the appdata TEA / optimization screening workflow

Workflow: `appdata_tea_input_generator.py` → `appdata_tea.py` (TEA) → `appdata_opti_screening.py` (optimization screening).
The optimization screening is only implemented for `separation_type = 'impurity_removal'`
(index 0 / `_1` = main solute, index 1 / `_2` = impurity).

## 1. TEA inputs (`data/appdata/tea_samples/*.csv`) — SI

Also the leading columns of every TEA results file (all columns before `concentration_membrane_source`);
`python unpack_data.py tea-inputs` writes the input files from them.

| Column | Unit |
|---|---|
| `permeance` (solvent) | m³ m⁻² s⁻¹ Pa⁻¹ |
| `solute_permeance_1/2` | m s⁻¹ (classical SD, inferred at Δp = 30 bar, T = 293 K) |
| `solute_rejection_1/2` | – (predicted at 30 bar) |
| `solvent_viscosity` | Pa s |
| `solvent_density`, `solute_density_1/2` | kg m⁻³ |
| `solute_diffusivity_1/2` | m² s⁻¹ |
| `solute_mw_1/2` | kg mol⁻¹ |
| `solute_molar_volume_1/2` | m³ mol⁻¹ |
| `solute_solubility_1/2`, `solute_extractor_solubility_1/2` | mol m⁻³ |
| `solute_log_partition_1/2` | log10(–), K = c_extractor / c_solvent from SolProp dGsolv298: (dGsolv,solvent − dGsolv,extractor)/(RT ln10); `solute_extractor_solubility` = `solute_solubility` × K, not capped |

## 2. Pure TEA (`model/energetics.py`, `model/dataset_calculations.py`)

Internally fully SI: flows m³ s⁻¹, pressures Pa (feed 3·10⁶ Pa, permeate 0), concentrations mol m⁻³,
areas m², temperature K (node model 293 K), energies J.

TEA output columns (`results_appdata/tea/*_results.csv`):

| Columns | Unit |
|---|---|
| `*_energy`, `lowest_energy` | J mol⁻¹ of main solute (product) |
| `*_recovery`, `recovery_*`, `highest_recovery` | – (fraction) |
| `*_no_stages` | – (count) |
| `*_total_area` | m² |
| `tnf_solvent_consumption`, `ext_solvent_consumption` | m³ mol⁻¹ (solvent per mol of main solute leaving the ternary step) |
| `energy_reduction`, `*_gwp_reduction`, `*_cost_reduction` | – (fraction relative to extraction–evaporation) |

## 3. Pure optimization (`optimization/`)

### Pyomo model (`opti_model.py`, `optimization_sd.py`; `pm` dictionary)

| Quantity | Unit |
|---|---|
| Flows (`F_feed`, `F_dil_feed`, `F0`, `Fr`, `Fp`, `Lambda`, `Pi`, `d`, `f`) | m³ h⁻¹ |
| Pressures (`p_feed`, `p0`, `pp`, `pr`, `dp`, `dp_max`, `p_pump`) | bar |
| Concentrations | mol m⁻³ |
| Solvent permeance `P0` | m³ m⁻² h⁻¹ bar⁻¹ |
| Solute permeance `Li_list` / `L` | m h⁻¹ |
| Diffusivity `Di_list` | m² h⁻¹ |
| Molar volume `nu_list` | m³ mol⁻¹ |
| Viscosity `eta` | kg m⁻¹ h⁻¹ |
| Density `rho` | kg m⁻³ |
| Solvent flux `Jv` | m h⁻¹; solute flux `J`: mol m⁻² h⁻¹ |
| Mass transfer coefficient `k_mass` | m h⁻¹ |
| Area `A` | m² per element |
| `power`, `Psi_*` | bar m³ h⁻¹ (× 10⁵/3600 → W) |
| `retentate_molar_power`, `permeate_molar_power` | bar m³ h⁻¹ (= power / recovery; **not** per mol) |
| Normalized variables (`LambdaNorm`, `PiNorm`, `dNorm`, `fNorm`), recoveries, separation factors | – |

### Simulation (`nf_simulation.py`, `membrane_transport.py`; `pm_sim` dictionary)

Same as the Pyomo model except pressures in **Pa** and `P0` in m³ m⁻² h⁻¹ Pa⁻¹.
`total_power` is in Pa m³ h⁻¹, so `total_power / (F·c)` with F in m³ h⁻¹ gives J mol⁻¹ directly.

Solution-diffusion variant (`pm['sd_variant']`): `'simplified'` (default, J = L(Cm − Cp)) or
`'classical'` (J = L(Cm − Cp·exp(−ν Δp_net / RT)), as in the TEA).

## 4. Optimization screening output (`results_appdata/tea_opti/*_opti.csv`) — SI

All TEA columns are carried over unchanged (units as in section 2). The added columns are converted
back to SI so that they are directly comparable with the TEA columns:

| Columns | Unit |
|---|---|
| `opt_*_energy`, `cmp_*_energy`, `opt_lowest_energy`, `opt_nf_ternary_sim_energy` | J mol⁻¹ of main solute |
| `opt_nf_ternary_power` | W |
| `opt_feed_flow`, `opt_nf_ternary_F_product`, `opt_nf_ternary_dilution_flow`, `opt_tnf_tea_dilution`, `opt_tnf_dilution_cap` | m³ s⁻¹ |
| `opt_nf_ternary_p_feed`, `opt_nf_ternary_pp_list`, `opt_conc_nf_p_feed`, `opt_conc_nf_pp_list` | Pa |
| `opt_feed_c_*` (TNF feed as used, TEA halving included), `opt_conc_target`, `opt_nf_ternary_c_*`, `opt_conc_shift_concentration` | mol m⁻³ |
| `opt_solute_permeance_1/2` | m s⁻¹ |
| `opt_*_total_area` | m² |
| `opt_tnf_solvent_consumption`, `opt_solvent_consumption_for_best` | m³ mol⁻¹ per mol of main solute leaving the ternary step (TEA basis) |
| `opt_nf_coupled_solvent_consumption` | m³ mol⁻¹ per mol of final product (concentration losses included) |
| `*_recovery`, `*_separation_factor`, `opt_sf_target`, `*_reduction`, `*Norm`, `opt_feed_scale` | – |
| `*_n_stages_*`, `*_no_stages`, `opt_*_starts`, `opt_*_inits` | – (count) |
| `opt_time_s` | s |

Notes:
- Solvent consumption of the optimized ternary NF is the dilution solvent: Σd / (product molar flow).
  The TEA value for ternary NF is a stage-cut estimate of the same quantity.
- Records with `opt_status = 'tea_copied_stage_cap'` contain TEA values in the `opt_` columns.
- `opt_tnf_tea_dilution`: total dilution of the TEA ternary cascade (stage-cut estimate, 0.75·(n−1) feed flows
  for a retentate product, 0.25·(n−1) for a permeate product); `opt_tnf_dilution_cap` = `--dilution-cap-factor` × that.
- Only a sample is screened (`SAMPLE_*` in `appdata_opti_screening.py`): selected product-impurity pairs
  (`pair_idx`, all their parameter samples), sampled independently per solvent and listed in `results_appdata/tea_opti/<pair>_<solvent>_<ratio>[_best]_samples.csv` (`_best`: `--sample-criterion best`, also on the `_opti.csv` files).
