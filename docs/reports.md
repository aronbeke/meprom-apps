# Reports

## Case studies for the API scaffold panel (`apis.png`)

Source of the data:

- **Figure:** `figures_appdata/main_plot_chemical_categories/apis.png`.
- **Separation:** API-P / API-R in Acetonitrile, 10 → 100.
- **One point per solute pair:** a pair is plotted if ternary NF is best in more than half of its uncertainty samples (the "NF best in more than half of the samples" category of the robustness figure). Its position is the median over the samples in which NF is best; samples where NF is infeasible have no NF energy or recovery.
- **Opacity:** shows the spread over the NF-best samples: the energy range in decades (log₁₀ max/min) or the recovery range (max − min), whichever is larger after scaling. A spread of 2 decades or 0.5 recovery counts as fully uncertain, drawn faintest.
- **Case studies:** marked with an X, with min–max whiskers over the NF-best samples.
- **Per-pair values:** `results_appdata/plotted_pairs_Acetonitrile.csv`, written by `main_apis` in `appdata_figures_extra.py`.
- **Solvent overview:** taken from all TEA records of `fda_retro`: 9 solvents × 5 uncertainty samples.

How the values are defined:

- **Uncertainty:** values are the median (min–max) over the uncertainty samples in which NF is best, as plotted. *n* is the number of such samples out of 5.
- **Log rejection selectivity:** log₁₀ max[(1−R₁)/(1−R₂), (1−R₂)/(1−R₁)].
- **Energy:** the molar energy demand of the coupled NF route.
- **Recovery:** the product recovery of the coupled NF route.

### 1. Industrially relevant: semisynthetic penicillins / side-chain acid

Flucloxacillin, dicloxacillin and oxacillin are high-volume antibiotics. Each is made by acylating the 6-APA penicillin core with its isoxazole side chain. Leftover side-chain acid is therefore a real impurity of the final step.

**Flucloxacillin / 3-(2-chloro-6-fluorophenyl)-5-methylisoxazole-4-carboxylic acid**

- API-P: `[H][C@]12SC(C)(C)[C@@H](N1C(=O)[C@H]2NC(=O)C1=C(C)ON=C1C1=C(F)C=CC=C1Cl)C(O)=O` (MW 453.1)
- API-R: `Cc1onc(-c2c(F)cccc2Cl)c1C(=O)O` (MW 255.0)
- Tanimoto similarity 0.52. Ternary membrane: GMT-oNF-2 in all samples.

| Quantity (Acetonitrile, NF best, n = 5/5) | Median | Min – max |
|---|---|---|
| Log rejection selectivity | 1.17 | 0.70 – 1.23 |
| Rejection product / impurity | 0.976 / 0.76 | 0.970 – 0.984 / 0.49 – 0.88 |
| Molar energy demand, coupled NF (J mol⁻¹) | 2.3 × 10⁶ | 1.4 × 10⁶ – 7.5 × 10⁶ |
| Product recovery, coupled NF (–) | 0.80 | 0.53 – 0.82 |

Across all solvents:

- NF is best in 7 of 9 solvents in at least 80% of the samples.
- Extraction is infeasible in most records: 73% are "only NF feasible" and only 18% are "both feasible".
- The median NF recovery is about 0.8 in Acetonitrile and in Methanol.

**Dicloxacillin / 3-(2,6-dichlorophenyl)-5-methylisoxazole-4-carboxylic acid** shows the same picture:

- API-P: `[H][C@]12SC(C)(C)[C@@H](N1C(=O)[C@H]2NC(=O)C1=C(C)ON=C1C1=C(Cl)C=CC=C1Cl)C(O)=O` (MW 469.0)
- API-R: `Cc1onc(-c2c(Cl)cccc2Cl)c1C(=O)O` (MW 271.0)
- Tanimoto similarity 0.47. Ternary membrane: GMT-oNF-2.

| Quantity (Acetonitrile, NF best, n = 5/5) | Median | Min – max |
|---|---|---|
| Log rejection selectivity | 0.88 | 0.76 – 1.71 |
| Rejection product / impurity | 0.954 / 0.52 | 0.916 – 0.991 / 0.47 – 0.65 |
| Molar energy demand, coupled NF (J mol⁻¹) | 1.9 × 10⁶ | 1.2 × 10⁶ – 2.1 × 10⁶ |
| Product recovery, coupled NF (–) | 0.66 | 0.55 – 0.94 |

Across all solvents:

- NF is best in 41 of 45 records.
- 80% of the records are "only NF feasible".

**Message.** For these widely produced antibiotics, NF is not only the more efficient route: in most cases it is the only feasible one. NF recovers about 65–80% of the product (median) at about 2 × 10⁶ J mol⁻¹.

### 2. Challenging: thiothixene / N-desmethyl thiothixene

Thiothixene is an antipsychotic. The impurity is its precursor before the final N-methylation of the piperazine, so the two molecules differ by one methyl group.

- API-P: `CN(C)S(=O)(=O)C1=CC2=C(SC3=CC=CC=C3\C2=C\CCN2CCN(C)CC2)C=C1` (MW 443.2)
- API-R: `CN(C)S(=O)(=O)c1ccc2c(c1)/C(=C\CCN1CCNCC1)c1ccccc1S2` (MW 429.2)
- Tanimoto similarity 0.82. MW ratio 1.03. Ternary membrane: SS336.

| Quantity (Acetonitrile, NF best, n = 3/5) | Median | Min – max |
|---|---|---|
| Log rejection selectivity | 1.28 | 0.36 – 1.42 |
| Rejection product / impurity | 0.991 / 0.90 | 0.763 – 0.996 / 0.82 – 0.90 |
| Molar energy demand, coupled NF (J mol⁻¹) | 4.4 × 10⁶ | 2.5 × 10⁶ – 1.7 × 10⁸ |
| Product recovery, coupled NF (–) | 0.87 | 0.01 – 0.90 |

The three NF-best samples split into two outcomes:

- **Two samples work well:** recovery 0.90 and 0.87, energy 4.4 × 10⁶ and 2.5 × 10⁶ J mol⁻¹, log rejection selectivity 1.4 and 1.3.
- **One sample is marginal:** recovery 0.01, energy 1.7 × 10⁸ J mol⁻¹.

In the other two Acetonitrile samples extraction is best.

Across all solvents the records split as follows:

| Feasibility | Share of records |
|---|---|
| Only extraction feasible | 40% |
| Both feasible | 31% |
| Infeasible | 16% |
| Only NF feasible | 13% |

**Message.** This pair sits at the opposite end from the cases where the Fig. 2 drivers favour NF: nearly identical MW and high similarity. NF can still deliver high recovery at low energy, but whether it does depends strongly on the rejection uncertainty. It is a good example of both what NF can achieve and where it is limited.

### Alternative: cetirizine / 2-[2-(piperazin-1-yl)ethoxy]acetic acid (solvent dependence)

Cetirizine is a high-volume antihistamine.

- API-P: `OC(=O)COCCN1CCN(CC1)C(C1=CC=CC=C1)C1=CC=C(Cl)C=C1` (MW 388.2)
- API-R: `O=C(O)COCCN1CCNCC1` (MW 188.1)
- Tanimoto similarity 0.44. Ternary membrane: DM150.

| Quantity (Acetonitrile, NF best, n = 5/5) | Median | Min – max |
|---|---|---|
| Log rejection selectivity | 0.99 | 0.44 – 1.14 |
| Rejection product / impurity | 0.957 / 0.72 | 0.937 – 0.984 / 0.58 – 0.83 |
| Molar energy demand, coupled NF (J mol⁻¹) | 2.9 × 10⁶ | 2.1 × 10⁶ – 2.1 × 10⁷ |
| Product recovery, coupled NF (–) | 0.73 | 0.23 – 0.80 |

**Message.** The best technology depends on the solvent:

- NF is best in Acetone, Acetonitrile, DMF and Methanol (all samples).
- Extraction is best in Ethyl acetate, MeTHF, Toluene and Water.

### Caveat: energy reduction

Do not quote the energy reduction for these cases. Many records show 100% only because the extraction–evaporation reference is effectively infeasible: its energy is finite but meaningless, around 10²¹–10³⁴ J mol⁻¹. Recovery, rejection selectivity, NF energy and the NF-best share are the meaningful numbers.

## Optimization screening (`figures_appdata/main_plot_optimization`)

Source: `results_appdata/tea_opti/*_Acetonitrile_10_to_100_opti.csv`, produced by `appdata_opti_screening.py`. The figures are drawn by `main_opti_parity` (`opti_energy_parity`) and `main_opti_overview` (`opti_overview`: panels 1 screening status, 2 technology shift, 3 NF energy vs TEA design, 4 mean energy reduction) in `appdata_figures_main.py`.

### What was screened

- **Pair selection:** for each of the 8 dataset pairs, 50 solute pairs were drawn at random (seed 0). A pair was eligible if ternary NF was feasible in the TEA in at least one of its 5 uncertainty samples (`SAMPLE_CRITERION = 'feasible'`, `SAMPLE_PAIR_FEASIBILITY = 'any'`).
- **Records:** all 5 uncertainty samples of each selected pair were screened, including samples where ternary NF is infeasible in the TEA. In Acetonitrile this gives 1951 records, i.e. pair × sample combinations; some dataset pairs have fewer than 250 because invalid records were removed.
- **Optimization:** each record's ternary NF cascade from the TEA was re-optimized (minimum molar energy at the TEA separation target), then the concentration step after it, and finally the full NF route was re-evaluated.

Each record ends in one of these states:

| Status | Meaning | Share of all records |
|---|---|---|
| `optimal` | The optimization converged; optimized NF route available | 37.9% (739) |
| `tnf_infeasible` | Ternary NF infeasible in the TEA: no design to optimize | 23.9% (466) |
| `tnf_not_converged` | The optimizer ran but returned no solution; the TEA design is kept | 19.6% (382) |
| `tea_copied_stage_cap` | More stages needed than the optimizer allows; not attempted, TEA results copied | 18.7% (364) |

Among the records where ternary NF is feasible (1485), 49.8% are optimal.

Per dataset pair (records):

| Dataset pair | Screened | Optimal | TNF infeasible | Not converged | Stage cap | Optimal among TNF-feasible (%) | Extraction → NF |
|---|---|---|---|---|---|---|---|
| API-P / Genotoxins | 245 | 99 | 70 | 35 | 41 | 56.6 | 21 |
| API-P / API-R | 227 | 83 | 53 | 43 | 48 | 47.7 | 10 |
| API-P / Organocatalysts | 241 | 88 | 52 | 49 | 52 | 46.6 | 4 |
| API-P / API-I | 239 | 83 | 59 | 57 | 40 | 46.1 | 3 |
| Synthetic-P / Genotoxins | 250 | 75 | 62 | 53 | 60 | 39.9 | 6 |
| Synthetic-P / Synthetic-R | 250 | 131 | 46 | 35 | 38 | 64.2 | 11 |
| Synthetic-P / Organocatalysts | 249 | 101 | 52 | 48 | 48 | 51.3 | 1 |
| Synthetic-P / Synthetic-I | 250 | 79 | 72 | 62 | 37 | 44.4 | 10 |

### Which records each figure uses

The three figures use different sets of records, which is why the parity plot shows almost universal improvement while fewer than half of the screened records are optimal.

- **`opti_overview` panel 1 (screening status): all 1951 screened records.** These are status shares per dataset pair. The TNF-infeasible share is shown on purpose: for about a quarter of the samples there is no NF design to optimize.
- **`opti_energy_parity`: only the 739 optimal records** (finite TEA and optimized NF route energies). The figure states "n = 739 optimal / 1951 screened". Of these, 98.4% have a lower NF route energy than the TEA design, with a median reduction of 87%. The per-pair median reduction, as mean ± SD over the 5 uncertainty samples, ranges from 84.8 ± 2.3% (API-P / Genotoxins) to 89.2 ± 1.4% (Synthetic-P / Synthetic-R).
- **`opti_overview` panels 2 and 4 (technology shift, mean energy reduction): all 1951 records.** Panel 3 (NF energy vs TEA design) uses the 739 optimal records, like the parity plot.
  - **Best ternary technology:** recomputed with the optimized NF route energy where one exists, and with the TEA NF energy otherwise (not converged, stage cap, TNF infeasible).
  - **Extraction → NF:** 66 records (3.4%) switch, and none switch the other way. The NF-best share rises by 0.4 (Synthetic-P / Organocatalysts) to 8.6 (API-P / Genotoxins) percentage points.
  - **Mean energy reduction panel:** uses the records where both technologies are feasible in the TEA, with the same rule for which NF energy to use. The reduction rises by 0.7 (API-P / API-I) to 4.6 (API-P / Organocatalysts) percentage points.

### Caveats for the text and captions

- **Read the parity result conditionally:** when the optimization converges, it nearly always improves the TEA design. It does not mean that nearly all designs are improved.
- **The technology shift and the energy-reduction gain are lower bounds:** about half of the TNF-feasible records (not converged or stage cap) keep their TEA values.
- **Possible bias toward easier cases:** stage-capped records, which need many stages, are excluded from optimization by design, and convergence failures may also be more common for harder separations. The 87% median should therefore not be taken as representative of all screened records.
