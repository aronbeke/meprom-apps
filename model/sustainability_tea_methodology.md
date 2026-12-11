# Sustainability-TEA methodology

How the TEA results (`appdata_tea.py`, `model/dataset_calculations.py`) are extended with:
- CAPEX and total annualized cost (TAC);
- CO2 abatement cost;
- grid-decarbonization scenarios.

The GWP throughout is the TEA GWP: energy + membrane. Solvent burdens (production, incineration and purchase of the consumed solvent) are computed and reported in the statistics tables only, as `gwp_total` and `tac_incl_solvent`. They are **not** propagated into TAC, abatement cost, scenarios or figures, because solvent production, reuse and recycle need a dedicated model.

| Item | Location |
|---|---|
| Code | `model/capex.py`, `model/sustainability.py` |
| Workflow script | `appdata_sustainability.py` |
| Input data | `data/appdata/sustainability/` |
| Results | `results_appdata/sustainability/` |
| Figures | `python appdata_figures.py si_n_*` (appdata_figures_si.py) |

## 1. Workflow

```
python appdata_tea.py all <n> --cratio-0 10 --cratio-target 100            # TEA (unchanged)
python appdata_sustainability.py all <n> --cratio-0 10 --cratio-target 100 # this layer (~2 min on 10 cores)
```

The slurm TEA jobs (`slurm/cpu_run_tea1.sh`, `cpu_run_tea2.sh`) call the second line after the TEA. The layer only reads `results_appdata/tea/` and never changes the TEA results, so it can be re-run at any time. Re-run it whenever the TEA or any input below changes.

**Outputs:**
- `<dset1>_<dset2>_<solvent><suffix>_sustainability.csv.gz`: only the per-record values that are not in the TEA results. These are CAPEX, annualized CAPEX and fixed OPEX, solvent terms, TAC reduction and abatement costs per region, keyed by `pair_idx` and `sample_idx`. Join with the TEA file for anything else.
- `partial/*.json`: per-file, per-replicate sums of all reductions, including the scenario reductions and the OPEX and energy-GWP reductions the TEA already holds. They are not stored per record.
- `statistics_overall`, `statistics_by_combo`, `statistics_by_solvent_and_combo` (`<suffix>.csv`): mean ± SD over the replicates (`sample_idx`) of all reductions and of the abatement-cost statistics.
- `sustainability_by_country<suffix>.csv`: reductions computed with national prices and GWP factors.
- `sensitivity<suffix>.csv`: TAC reduction under the sensitivity cases.
- `parameters<suffix>.json`: every parameter and input table used in the run.

As a consistency check, the script recomputes the TEA OPEX and energy-GWP reductions per record and prints a warning if they differ from the TEA columns `<region>_cost_reduction` and `<region>_gwp_reduction`.

## 2. Routes and reductions

- **Reference:** extraction + evaporation (`ext-eva`).
- **Best route:** the coupled route of the energetically best ternary technology: `nf-cpld` if `best_ternary == nanofiltration`, `ext-cpld` if extraction. This is the same definition the TEA uses for its OPEX and GWP reductions.
- **Infeasible records:** records with `best_configuration == 'none'` get a 0 reduction and no abatement cost.

Every reduction follows the TEA rule (`dataset_calculations.reduction_calculation`):
- If the reference is 0, the reduction is 0.
- If the reference is infinite (extraction-evaporation infeasible) and the best route is feasible, the reduction is 1.
- Otherwise the reduction is max(0, (ref − best)/ref).

**Aggregation:** mean over records within a dataset pair, then mean over pairs. This is done per replicate, and the result is reported as mean ± SD over the replicates.

The country mapping (`appdata_tea.clipped_reduction`, used by `run_national_mapping` and `appdata_vis_common.national_reductions`) follows the same rule. Infeasible extraction with a feasible best route is always a 100 % reduction.

## 3. OPEX (TEA, unchanged)

Per mol product, region r:

```
OPEX_ref  = c_heat,r · E_heat,ref
OPEX_best = c_heat,r · E_heat + c_el,r · E_el + 500 USD/m² · A_spec / 8766 h
```

- E: TEA molar energies.
- A_spec: specific membrane area of the best route (m² h/mol).
- The membrane price is spread over a one-year lifetime, so the membrane elements are effectively a consumable.

The GWP terms have the same structure: heat and electricity factors (kg CO2eq/kWh) plus 5.357 kg CO2eq per m² of membrane.

Regional factors (`model/dataset_calculations.py`):

| Region | Electricity (kg/kWh) | Heat (kg/kWh) | Electricity (USD/kWh) | Heat (USD/kWh) |
|---|---|---|---|---|
| EUR | 0.430 | 0.457 | 0.449 | 0.194 |
| USA | 0.438 | 0.457 | 0.146 | 0.053 |
| IND | 1.222 | 0.457 | 0.117 | 0.060 |
| CHN | 0.899 | 0.457 | 0.088 | 0.045 |

Notes on the existing factors (not changed):
- **Electricity:** the factors are 1.3–1.8 times the 2023 direct power-sector intensities from IEA WEO-2024. They look like life-cycle (consumption-mix) factors.
- **Heat:** 0.457 kg CO2eq/kWh (0.127 kg/MJ) is an ecoinvent heat carbon footprint, IPCC method. It is a life-cycle factor of the ecoinvent heat dataset, which is not necessarily natural gas. Direct combustion of natural gas alone would be about 0.22–0.25 kg/kWh of useful heat (IPCC 2006 Vol. 2 Table 2.3: 56.1 t CO2/TJ, 80–90 % boiler efficiency).
  - Name the exact ecoinvent dataset in the manuscript.
  - The figures label it as fossil heat (TEA factor).

## 4. Solvent burdens (tables only)

The solvent consumed per mol product is the same quantity used for the solvent-consumption reduction:
- reference: `ext_solvent_consumption` (extractor);
- NF-best: `tnf_solvent_consumption` (dilution solvent of the ternary NF cascade);
- extraction-best: the extractor.

The extractor is heptane, or water for ethyl acetate, MeTHF and toluene (`solvents_appcat.csv`). Volumes are converted to mass with the solvent densities.

```
GWP_solvent      = m · (GWP_production + GWP_EoL) · (1 − recovery)
GWP_EoL          = 44.01 · n_C / M      (stoichiometric fossil CO2 of incineration, from SMILES;
                                         0 for biogenic solvents; no energy-recovery credit)
gwp_total        = GWP_energy+membrane (TEA) + GWP_solvent (+ heat of solvent recovery)
tac_incl_solvent = TAC + m · price (+ heat cost of solvent recovery)
```

These two metrics appear in the statistics tables and the country table only.

The feed solvent is the same in both routes and is not counted. Negative TEA consumptions (a few numerical artefacts) are set to NaN.

Solvent data (`data/appdata/sustainability/solvent_lca.csv`). Status:
- **V:** read in the primary source.
- **S:** seen in a search excerpt only; verify against the full text.
- **P:** placeholder.

| Solvent | GWP_prod (kg CO2eq/kg) | Status | Source | Biogenic | Price (USD/kg) | Price source |
|---|---|---|---|---|---|---|
| Acetone | 1.91 | V | ESIG/OSPA eco-profile (2021), EF3.0, cumene route | no | 0.9 | IMARC Q2 2025 |
| Acetonitrile | 2.96 (2.27–3.70) | S | Amelio et al., *Green Chem.* 16 (2014) 3045 | no | 2.0 | ChemAnalyst 2025 |
| Methanol | 0.764 | S | Amelio et al. 2014 | no | 0.5 | IMARC 2025 |
| Ethanol | 0.76 | S | bio-ethanol, source paper unidentified | yes | 0.73 | IMARC Q3 2025 |
| DMF | 2.5 | **P** | none found | no | 1.1 | ChemAnalyst / EMR 2025 |
| Ethyl acetate | 1.6 | S | *RSC Sustainability* 2024, doi:10.1039/D4SU00535J | no | 1.3 | ChemAnalyst 2025 / IMARC 2024 |
| 2-MeTHF | 0.191 | V | Slater et al., *J. Environ. Sci. Health A* 51 (2016) 487 (corncob furfural route, total emissions) | yes | 4.0 (rough) | Guidechem 2026 |
| Toluene | 1.32 | S | ecoinvent-based value, attribution unverified | no | 1.0 | IMARC Q3 2024 |
| n-Heptane | 0.901 (0.73–1.09) | S | Amelio et al. 2014 | no | 1.9 | IMARC Q3 2025 / ChemAnalyst Q4 2025 |
| Water | 0.001 | **P** | order of magnitude, deionised water | no | 0.001 | placeholder |

**Before publication:** replace the S and P values with one consistent database, for example ecoinvent 3.x cut-off market datasets with IPCC 2021 GWP100. The prices are indicative bulk technical-grade prices (accessed Nov 2026); pharma grade costs more.

**End-of-life convention:** the default is 100 % incineration without an energy-recovery credit. Incineration inventories: Seyler et al., *J. Clean. Prod.* 13 (2005) 1211; cement-kiln co-incineration: Seyler et al., *Int. J. LCA* 10 (2005) 120. `SOLVENT_RECOVERY` (default 0) and `EOL_INCINERATION` in `model/sustainability.py` control these tables.

## 5. CAPEX and TAC

```
TAC = OPEX (TEA, unchanged) + CAPEX · CRF / annual production + FIXED_OPEX_FRACTION · CAPEX / annual production
```

TAC per region uses the TEA heat and electricity prices. CAPEX itself is location-independent (USD).

**Plant basis:**
- Fixed capacity: `PLANT_CAPACITY_KG_PER_YEAR = 10 000` kg/a of product (solute 1), `OPERATING_HOURS = 8000` h/a.
- Product rate: P = capacity / (M₁ · hours), in mol/h.
- Each route is scaled to P using the TEA intensive quantities:
  - membrane area = specific area × P;
  - heat and pump duties = molar energy × P;
  - extractor flow = consumption × P.

**Equipment** (`model/capex.py`). Purchased cost uses Turton et al., *Analysis, Synthesis, and Design of Chemical Processes* (5th ed., 2018), Appendix A: log10 Cp0 = K1 + K2 log A + K3 (log A)², at CEPCI 397 (2001), escalated to CEPCI 797.9 (2023 annual average, *Chemical Engineering*).
- Above the validity range: the size is split into identical parallel units.
- Below the range: scaled from the smallest correlated size with the six-tenths rule.

| Item | Sizing | Correlation (K1, K2, K3; range) | Bare-module factor |
|---|---|---|---|
| NF high-pressure pumps | one per stage of the base train (`*_no_stages`); total shaft power = 0.85 · E_el · P | reciprocating pump 3.8696, 0.3161, 0.1220; 0.1–200 kW | B1 + B2 F_M F_P = 1.89 + 1.35 · 2.4 (SS) · 1.27 (29 barg) = 6.0 |
| NF pressure vessels | one per 3 elements of 40 m² (TEA stage) | **assumption** 5000 USD per housing | 2.0 (**assumption**: skid installation, piping, instrumentation) |
| Membrane elements | not in CAPEX (charged in the TEA OPEX every year) | – | – |
| Evaporator (3 effects) | latent load Q = E_heat · 2.6 / (1 − 0.5) · P (inverse of the TEA evaporation model); area = N · Q / (U ΔT_tot), U = 1000 W m⁻² K⁻¹, ΔT_tot = 40 K (**assumptions**) | forced circulation 5.0238, 0.3475, 0.0703; 5–1000 m² | 2.9 (recalled from Turton, **verify**) |
| Condenser | Q/N at U = 800 W m⁻² K⁻¹, ΔT = 15 K (**assumptions**) | fixed tube sheet 4.3247, −0.3030, 0.1634; 10–1000 m² | 1.63 + 1.66 · 2.73 (SS/SS, recalled) |
| Mixer (one per extraction stage) | (feed + extractor flow) × 2 min | vertical vessel 3.4974, 0.4485, 0.1074; 0.3–520 m³ | 2.25 + 1.82 · 3.1 (SS) = 7.9 |
| Settler (one per extraction stage) | area = flow / 5.9 m³ m⁻² h⁻¹ (2.4 US gpm/ft²), depth 1 m (**assumption**) | horizontal vessel 3.5565, 0.3776, 0.0905; 0.1–628 m³ | 1.49 + 1.52 · 3.1 = 6.2 |

Feed flow = P / 10 mol m⁻³ (TEA feed concentration). Sources of the mixer residence time and settler specific flow: industrial mixer-settler design practice (911Metallurgist, "Design of large scale mixer-settlers"). Correlation constants were cross-checked with ChemEngDPpy (github.com/weepctxb/ChemEngDPpy, CAPCOST basis).

**Economics:**
- Total module cost C_TM = 1.18 · ΣC_BM (Turton: 15 % contingency + 3 % fee; existing site, no grassroots auxiliary facilities).
- Annualization: CRF at 10 % discount rate and 10 years (0.163).
- `FIXED_OPEX_FRACTION = 0.18` · FCI per year. This is the FCI coefficient of Turton's cost of manufacturing without depreciation, COM_d = 0.180 FCI + 2.73 C_OL + 1.23 (C_UT + C_WT + C_RM). It covers maintenance, local taxes and insurance, operating supplies, and the FCI share of plant overhead and administration (Turton Table 8.2).
- Operating labour is not included; it is assumed equal for both routes at this scale.

**Sensitivities** (`sensitivity<suffix>.csv`): plant capacity 1 and 100 t/a; membrane housing cost ×3; 5 % discount rate with a 20-year lifetime.

The extraction CAPEX (mixer-settlers) is sized from the TEA extractor consumption. The number of mixer-settler stages is the TEA's `ext_stages_A` (equilibrium stages of the branch that delivers the product, at most 20). For TEA results without this column, 3 stages are assumed (`capex.N_EXTRACTION_STAGES`).

## 6. CO2 abatement cost (analysis 2)

```
AC = 1000 · (cost_best − cost_ref) / (GWP_ref − GWP_best)      [USD per t CO2eq avoided]
```

AC is defined only where the best route avoids emissions (GWP_ref > GWP_best) and is feasible. GWP is always the TEA energy + membrane GWP.
- **OPEX basis:** TEA OPEX.
- **TAC basis:** OPEX + annualized CAPEX + fixed OPEX.

A negative AC is a win–win: CO2 is avoided at a saving.

**Reported statistics:**
- the median AC;
- the share of records abating at all;
- the share abating at negative cost.

Each is reported per replicate and region, plus abatement-cost curves (records sorted by AC; median curve over replicates).

## 7. Grid-decarbonization scenarios (analysis 3)

The electricity GWP factor of region r is scaled by the ratio of the power-sector CO2 intensity in scenario year y to the 2023 value:

```
f_el,r(s, y) = max(f_el,r(TEA) · I_r(s, y) / I_r(2023), ELECTRICITY_FLOOR)
```

The ratio is used rather than the absolute intensity because the TEA factors are life-cycle factors.

- **I_r:** IEA *World Energy Outlook 2024* (CC BY-NC-SA 4.0), Annex A.
  - Regional intensities are a proxy: CO2 of the electricity and heat sectors (Table A.30) divided by electricity generation (Table A.16).
  - The proxy reproduces the official World STEPS ratio (2030: 0.69 vs 0.68 official, Table A.5a).
  - The official regional values are in the WEO-2024 free dataset (IEA login required) and can replace the proxy in `grid_scenarios.csv`.
  - Scenarios: STEPS and APS for 2030, 2035 and 2050. NZE is not given regionally and is omitted.
- **ELECTRICITY_FLOOR:** 0.03 kg/kWh, the life-cycle burden of low-carbon generation. This is an assumption, of the order of the IPCC AR5 WGIII Annex III medians for wind, nuclear, hydro and solar PV (about 10–50 g/kWh).
- **Heat:**
  - *fossilheat:* the TEA (ecoinvent) heat factor stays constant.
  - *elheat:* electrified heat from an electrode boiler at 99 % efficiency (Danish Energy Agency, *Technology Data – Energy Plants for Electricity and District Heating*, ch. 41) on the same scenario grid.
  - A high-temperature heat pump (COP about 2–3 for 100–150 °C steam; Arpagaus et al., *Energy* 152 (2018) 985) would scale the elheat heat GWP down by the COP. It is not modelled.
- **Prices:** not projected; scenarios affect GWP only, on the energy + membrane basis.

`grid_scenarios.csv` holds the intensities. Base factors and the floor are in `model/sustainability.py`.

## 8. Caveats

1. **Extraction feasibility.** The TEA (`model/energetics.py`) limits every extraction branch to `MAX_EXTRACTION_STAGES = 20` equilibrium stages. The limit applies to both cross-current batch extraction (fresh extractor in every stage) and counter-current extraction (Perry's/Kremser), at a fixed extractor-to-feed ratio of 1 per stage. Branches that need more stages are infeasible. The reference route (extraction-evaporation) is then infinite, and the reduction is 100 % if the TNF route is feasible.
   - For impurity removal only the branch of the main solute counts. For counter-current extraction into the extractor phase, the initial extraction contact is counted as a stage.
   - The stages are reported per product (`ext_stages_A`, `ext_stages_B`; inf = infeasible, NaN = not a product).
   - No minimum product recovery is imposed, as for NF. Product loss is penalized through the energy per mole of product. Extractor consumption can therefore remain very large for low-recovery records, which affects the solvent-consumption and CAPEX metrics. Medians are the robust statistic for these.
   - Before the limit, batch extraction had no stage cap and counter-current extraction was capped at 10 000 stages.
2. **Non-physical inputs.** Solubilities (in the solvent and in the extractor) outside 1e-10 to 1e5 mol/m³ make a record infeasible input (`tea_status`, `dataset_calculations.SOLUBILITY_BOUNDS`).
   - The upper bound exceeds the molar concentration of any pure liquid (water: 5.5e4 mol/m³).
   - The lower bound (1e-13 mol/L) is below the lowest measured aqueous solubilities (AqSolDB, logS ≈ −13).
   - Values outside this range are extrapolated predictions, up to 1e-179 and 1e209 mol/m³. They also produce non-physical partition coefficients (|log Φ| up to about 220) and negative extractor consumption.
   - About 8 % of the records are affected, mostly through the extractor solubility.
3. The OSN housing cost and the skid factor are assumptions; no citable OSN module, housing or installed-system cost was found. The membrane price (500 USD/m²) is the TEA value.
4. The evaporator bare-module factor and the SS/SS heat-exchanger material factor are recalled from Turton and must be verified.
5. Regional scenario intensities are a proxy (section 7); NZE is omitted.
6. The solvent LCA values are partly unverified (S and P status in section 4). They only affect the tables-only metrics.
