'''
National energy savings from membrane separations (manuscript paragraph "national energy-consumption reductions",
Supplementary Methods). Supersedes versions 1 and 2 of Energy_consumption.xlsx.

    savings = E_scope * s_sep * r

  E_scope  energy use of the scope (PJ/yr); energy use only, feedstock (non-energy use) excluded
  s_sep    share of E_scope used by separations (literature)
  r        mean energy reduction of NF vs extraction-evaporation from this project: avg_e_win (records where NF and
           extraction are both feasible), mean over dataset pairs, computed per replicate (sample_idx)

Uncertainty
  sd_model    replicate SD of r propagated to the result (model-input uncertainty of the project)
  low / high  scenario bounds: low/high of E_scope and s_sep combined with the lowest/highest per-pair mean r

Input:  results_appdata/tea_statistics/uncertainty_replicates_by_combo<TEA_SUFFIX>.csv
        (built by appdata_vis_common.uncertainty_statistics; run the figures/statistics first if it is missing)
Output: results_appdata/national_energy/national_energy_savings<TEA_SUFFIX>.csv
        results_appdata/national_energy/national_energy_savings_report<TEA_SUFFIX>.md

Usage:  python appdata_national_energy.py [--suffix _10_to_100]
'''
import argparse
import os

import pandas as pd

STAT_DIR = 'results_appdata/tea_statistics/'
OUT_DIR = 'results_appdata/national_energy/'
ACCESSED = '2026-12-08'

TBTU, MTCE, QUAD = 1.055056, 29.3076, 1055.056   # PJ per TBtu, per Mtce (7000 kcal/kgce), per quad

# ---------------------------------------------------------------------------------------------
# Sources (key -> reference); cited by key in the CSV and in the report
# ---------------------------------------------------------------------------------------------
SOURCES = {
    'sholl2016': 'Sholl, D. S. & Lively, R. P. Seven chemical separations to change the world. Nature 532, 435-437 (2016). '
                 'https://doi.org/10.1038/532435a (separations: 10-15 % of world energy consumption; full text not accessed, '
                 'paywalled). Georgia Tech press release with the "about half of US industrial energy" quote: '
                 'https://chbe.gatech.edu/news/2016/04/researchers-list-seven-chemical-separations-change-world',
    'oecd2009': 'IEA/OECD. Energy Technology Transitions for Industry: Strategies for the Next Industrial Revolution (2009), p. 128: '
                '"Separation technologies account for 40% to 45% of total final energy consumption in the chemical and '
                'petrochemical sector." https://www.oecd.org/content/dam/oecd/en/publications/reports/2009/09/'
                'energy-technology-transitions-for-industry_g1ghb3a0/9789264068612-en.pdf',
    'ornl2005': 'BCS Inc. & Oak Ridge National Laboratory for US DOE ITP. Materials for Separation Technologies: Energy and '
                'Emission Reduction Opportunities (May 2005): separations ~4,500 TBtu/yr, ~22 % of all US in-plant energy use; '
                '"approximately 40% of the chemical industries\' energy usage". '
                'https://www1.eere.energy.gov/manufacturing/industries_technologies/imf/pdfs/separationsreport.pdf',
    'iets': 'IEA IETS TCP Annex IX. Energy efficient separation systems: separations "account for 45 % of all the process '
            'energy used by the chemical and petroleum refining industries". '
            'https://iea-industry.org/technical-report-energy-efficient-separation-systems/',
    'gao2023': 'Gao et al. A Technical Roadmap for China\'s Petrochemical Industry Upgrading to Achieve Carbon Neutrality. '
               'Engineering 29, 55-58 (2023). https://www.engineering.org.cn/engi/EN/10.1016/j.eng.2023.05.021 '
               '(RETRACTED; not used, listed because version 2 cited it)',
    'lbnl2008': 'Galitsky, C., Chang, S.-C., Worrell, E. & Masanet, E. Energy Efficiency Improvement and Cost Saving '
                'Opportunities for the Pharmaceutical Industry. LBNL-57260-Revision (2008), Table 3: HVAC 65 %, plug loads & '
                'processes 25 %, lighting 10 %; bulk manufacturing 35 % of facility energy. https://www.osti.gov/servlets/purl/929403',
    'gsk': 'Constable, Jimenez-Gonzalez, Henderson (GSK). Green chemistry presentation: solvent use (excl. incineration) '
           'ca. 75 % of API life-cycle energy. https://www.chem.rochester.edu/notvoodoo/documents/GSK_Green_Chemistry_2011.pdf',
    'iea_chem': 'IEA. Chemicals (tracking report): about half of the chemical sector\'s energy input is feedstock. '
                'https://origin.iea.org/reports/chemicals',
    'eia_ind': 'US EIA. Use of energy explained: Energy use in industry (MECS 2022 table: chemicals fuel 2,985 TBtu, '
               'nonfuel 4,474 TBtu, total 7,459 TBtu; all manufacturing fuel 11,928 TBtu). '
               'https://www.eia.gov/energyexplained/use-of-energy/industry.php',
    'mecs2018': 'US EIA. Manufacturing Energy Consumption Survey 2018, Tables 1.2 (first use), 2.1 (nonfuel), 3.1 (fuel). '
                'https://www.eia.gov/consumption/manufacturing/data/2018/',
    'eia_us': 'US EIA. U.S. energy facts explained: total primary energy consumption 94.21 quads (2024). '
              'https://www.eia.gov/energyexplained/us-energy-facts/data-and-statistics.php',
    'eurostat_ind': 'Eurostat. Final energy consumption in industry - detailed statistics: chemical & petrochemical 1,888 PJ '
                    '(2024; 1,892 PJ in 2022). https://ec.europa.eu/eurostat/statistics-explained/index.php?title='
                    'Final_energy_consumption_in_industry_-_detailed_statistics',
    'eurostat_ov': 'Eurostat. Energy statistics - an overview: gross available energy 55,790 PJ (2024). '
                   'https://ec.europa.eu/eurostat/statistics-explained/index.php?title=Energy_statistics_-_an_overview',
    'nbs_yb': 'National Bureau of Statistics of China. China Statistical Yearbook 2024, Table 9-9 Energy Consumption by Sector '
              '(2022): Manufacture of Raw Chemical Materials and Chemical Products 66,327 x10^4 tce; Manufacture of Medicines '
              '2,603 x10^4 tce. https://www.stats.gov.cn/sj/ndsj/2024/html/E09-09.jpg',
    'nbs_2024': 'National Bureau of Statistics of China. Statistical Communique 2024: total energy consumption 5.96 billion tce. '
                'https://www.stats.gov.cn/english/PressRelease/202502/t20250228_1958822.html (value read from a page summary)',
    'frontiers2022': 'Li et al. Paths to carbon neutrality in China\'s chemical industry. Front. Environ. Sci. 10, 999152 (2022): '
                     'chemical industry 567.23 Mtce in 2020 (version 1 value). '
                     'https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2022.999152/full',
    'mospi2025': 'MoSPI, Government of India. Energy Statistics India 2025, Chapter 7, Table 7.6 Energy Balance of India '
                 '2023-24 (P): TPES 37,813 PJ; chemical and petrochemical 508 PJ (coal 18, oil products 490). '
                 'https://mospi.gov.in/sites/default/files/publication_reports/Energy_Statistics_2025/Chapter7_27032025.pdf',
    'iced': 'NITI Aayog ICED. Chemicals and petrochemicals (FY24): fuel use in tonnes only (version 2 value not reproducible). '
            'https://iced.niti.gov.in/energy/end-use/industry/chemicals-and-petrochemicals/',
    'eia_sau': 'US EIA international data, Saudi Arabia primary energy consumption 11.686 quads (2023), read via '
               'https://www.theglobaleconomy.com/Saudi-Arabia/prime_energy_consumption/ (EIA country page not reachable)',
    'enerdata': 'Enerdata World Energy & Climate Statistics Yearbook (version 1 national totals, replaced). '
                'https://yearbook.enerdata.net/total-energy/world-consumption-statistics.html',
}

# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
REDUCTION_GROUPS = {   # key -> (pair prefixes, description)
    'all': (None, 'all 14 dataset pairs'),
    'pharma': (('fda_',), 'FDA API products: fda_genotoxic, fda_retro, fda_catalyst, fda_fda_i'),
    'synthetic': (('uspto_p_',), 'USPTO products: uspto_p_genotoxic, uspto_p_uspto_r, uspto_p_catalyst, uspto_p_uspto_i'),
    'pharma_synthetic': (('fda_', 'uspto_p_'), 'FDA + USPTO product pairs'),
}

SEP_SHARE = {   # key -> (central, low, high, sources, note)
    'chem': (0.425, 0.40, 0.45, 'oecd2009; ornl2005; iets',
             'separations 40-45 % of final energy in the chemical & petrochemical sector (OECD/IEA); ~40 % (ORNL); '
             '45 % of process energy in chemicals + refining (IETS). Central = midpoint'),
    'national': (0.10, 0.10, 0.15, 'sholl2016',
                 'separations 10-15 % of world energy consumption; central kept at 10 % (conservative, as in the manuscript)'),
    'pharma': (0.149, 0.10, 0.26, 'lbnl2008; gsk; oecd2009',
               'ESTIMATE, no direct literature value. central = 0.35 (bulk API manufacturing share of plant energy, LBNL) x '
               '0.425 (chemical separation share); low = 0.25 (process share, LBNL) x 0.40; high = 0.35 x 0.75 (GSK: solvent '
               'use ~75 % of API life-cycle energy, as upper proxy for separations within API synthesis)'),
}

CN_CHEM_TOTAL = 663.27 * MTCE   # NBS 2022, incl. energy used as raw material
E_CHEM = [   # region, scope, year, central, low, high, sources, note
    ('USA', 'chemical industry (NAICS 325), energy use', '2022', 2985 * TBTU, 2985 * TBTU, 2985 * TBTU, 'eia_ind',
     'fuel = first use minus feedstock, incl. electricity'),
    ('EU-27', 'chemical & petrochemical industry (NACE 20+21), final energy', '2024', 1888, 1888, 1888, 'eurostat_ind',
     'energy use only; non-energy use reported separately'),
    ('China', 'chemical raw materials & products, energy use', '2022', 0.5 * CN_CHEM_TOTAL, 0.4 * CN_CHEM_TOTAL,
     0.6 * CN_CHEM_TOTAL, 'nbs_yb; iea_chem',
     f'NBS total {CN_CHEM_TOTAL:.0f} PJ includes feedstock; 50 % (40-60 %) taken as energy use (IEA: about half of '
     'chemical-sector input is feedstock; US and EU feedstock shares ~60 %)'),
    ('India', 'chemical & petrochemical industry, final energy', '2023-24(P)', 508, 508, 508, 'mospi2025',
     'non-energy use excluded; electricity not allocated to the sector by MoSPI, so an underestimate'),
]

E_NATIONAL = [   # region, year, PJ, sources
    ('USA', '2024', 94.21 * QUAD, 'eia_us'),
    ('EU-27', '2024', 55790, 'eurostat_ov'),
    ('China', '2024', 5960 * MTCE, 'nbs_2024'),
    ('India', '2023-24(P)', 37813, 'mospi2025'),
    ('Saudi Arabia', '2023', 11.686 * QUAD, 'eia_sau'),
]

E_SUB = [   # region, kind, scope, year, PJ, sources, note
    ('USA', 'pharma', 'pharmaceuticals & medicines (NAICS 3254)', '2018', 115 * TBTU, 'mecs2018',
     'first use 115 TBtu (Table 1.2); fuel 114 TBtu (Table 3.1); feedstock ~0'),
    ('China', 'pharma', 'manufacture of medicines', '2022', 26.03 * MTCE, 'nbs_yb', ''),
    ('USA', 'synthetic', 'other basic organic chemicals (NAICS 325199), energy use', '2018', (1366 - 801) * TBTU, 'mecs2018',
     'first use 1,366 TBtu (Table 1.2) minus nonfuel 801 TBtu (Table 2.1); proxy for fine/synthetic organic chemicals'),
]

REVIEW = [   # item, version, finding
    ('r = 46 %', 'paragraph / v1',
     'Superseded: the current project mean is {r_all}. 46 % is now about the lowest per-pair mean.'),
    ('50 % of industrial energy', 'paragraph / v1',
     'Wording mismatch: v1 applied 50 % to chemical-industry energy, not to industrial energy. "About half of US industrial '
     'energy" is a press-release quote (Sholl & Lively) and conflicts with ORNL 2005 (22 % of US in-plant manufacturing '
     'energy). Replaced by 40-45 % of chemical-sector energy (OECD/IEA 2009, ORNL 2005).'),
    ('90 % reduction (Sholl & Lively)', 'paragraph',
     'Not verified (paywalled). Keep only as context, not as a number to compare against.'),
    ('mixed methods across countries', 'v1',
     'EU/USA/China: 50 % of chemical energy; India/Saudi Arabia: 10 % of national energy. The two methods differ by 2-4x, so '
     'the countries were not comparable. Now every country gets both methods (A and B).'),
    ('feedstock in chemical energy', 'v1',
     'USA 7,875 PJ and China 16,624 PJ include feedstock (non-energy use), which separations do not consume. Now energy use only.'),
    ('Enerdata national totals', 'v1',
     'EU 832 Mtoe (34,834 PJ) is far below Eurostat gross available energy (55,790 PJ). Replaced by official statistics.'),
    ('USA total 12,584 PJ', 'v2',
     'This is total US manufacturing fuel use (11,928 TBtu, MECS 2022) in PJ, not national consumption. The chemical value '
     '3,149 PJ (2,985 TBtu) is correct and kept.'),
    ('EU 50 % (Engineering 2023)', 'v2',
     'Article retracted; the 50 % referred to the Chinese petrochemical process chain. Not used.'),
    ('country-specific separation shares', 'v2',
     'No source gives country-specific shares; one range (40-45 %) is used for all countries.'),
    ('China 22,876 PJ, India 1,680 PJ', 'v2',
     'Not verifiable (CEIC paywall; ICED lists fuels in tonnes). Replaced by NBS 2022 and MoSPI 2023-24.'),
]


# ---------------------------------------------------------------------------------------------
# Calculation
# ---------------------------------------------------------------------------------------------
def energy_reductions(suffix):
    '''Per group: mean and replicate SD of the pair-mean avg_e_win, and per-pair min / max / SD (fractions).'''
    path = f'{STAT_DIR}uncertainty_replicates_by_combo{suffix}.csv'
    vals = pd.read_csv(path)
    out = {}
    for key, (prefixes, desc) in REDUCTION_GROUPS.items():
        sub = vals if prefixes is None else vals[vals['pair'].str.startswith(prefixes)]
        per_rep = sub.groupby('sample_idx')['avg_e_win'].mean() / 100
        per_pair = sub.groupby('pair')['avg_e_win'].mean() / 100
        out[key] = dict(mean=per_rep.mean(), sd=per_rep.std(ddof=1), lo=per_pair.min(), hi=per_pair.max(),
                        pair_sd=per_pair.std(ddof=1), n_pairs=per_pair.size, n_rep=per_rep.size, desc=desc)
    return out, path


def build(suffix):
    R, rpath = energy_reductions(suffix)
    rows = []

    def add(**kw):
        rows.append(kw)

    for k, r in R.items():
        add(section='input_energy_reduction', item=f'r_{k}', scope=r['desc'], year=f'TEA {suffix}',
            central=100 * r['mean'], sd_model=100 * r['sd'], low=100 * r['lo'], high=100 * r['hi'], unit='%',
            formula='mean over pairs of avg_e_win (both feasible); sd_model: SD over replicates; low/high: per-pair min/max',
            sources=rpath, note=f"between-pair SD {100 * r['pair_sd']:.1f} pp; {r['n_pairs']} pairs, {r['n_rep']} replicates")
    for k, (c, lo, hi, src, note) in SEP_SHARE.items():
        add(section='input_separation_share', item=f's_{k}', central=100 * c, low=100 * lo, high=100 * hi, unit='%',
            sources=src, note=note)
    for region, scope, year, c, lo, hi, src, note in E_CHEM:
        add(section='input_energy', item='E_chem', region=region, scope=scope, year=year, central=c, low=lo, high=hi,
            unit='PJ/yr', sources=src, note=note)
    add(section='input_energy', item='E_chem', region='Saudi Arabia', scope='chemical industry', unit='PJ/yr',
        note='no sector data found; only method B is used')
    for region, year, c, src in E_NATIONAL:
        add(section='input_energy', item='E_national', region=region, scope='national primary energy', year=year,
            central=c, low=c, high=c, unit='PJ/yr', sources=src)
    for region, kind, scope, year, c, src, note in E_SUB:
        add(section='input_energy', item=f'E_{kind}', region=region, scope=scope, year=year, central=c, low=c, high=c,
            unit='PJ/yr', sources=src, note=note)

    def result(method, region, scope, year, e, s, r, formula, src, note=''):
        (ec, el, eh), (sc, sl, sh) = e, s[:3]
        add(section='result_separation_energy', item=method, region=region, scope=scope, year=year, central=ec * sc,
            low=el * sl, high=eh * sh, unit='PJ/yr', formula=formula.rsplit(' x r', 1)[0], sources=src)
        add(section='result_savings', item=method, region=region, scope=scope, year=year, central=ec * sc * r['mean'],
            sd_model=ec * sc * r['sd'], low=el * sl * r['lo'], high=eh * sh * r['hi'], unit='PJ/yr', formula=formula,
            sources=src, note=note)

    for region, scope, year, c, lo, hi, src, _ in E_CHEM:
        result('A_chemical_industry', region, scope, year, (c, lo, hi), SEP_SHARE['chem'], R['all'],
               'E_chem x s_chem x r_all', f"{src}; {SEP_SHARE['chem'][3]}",
               'recommended main estimate' + ('; electricity not in E_chem (underestimate)' if region == 'India' else ''))
    for region, year, c, src in E_NATIONAL:
        result('B_national_all_separations', region, 'all separations, national', year, (c, c, c), SEP_SHARE['national'],
               R['all'], 'E_national x s_national x r_all', f"{src}; {SEP_SHARE['national'][3]}",
               'economy-wide upper scenario: assumes the project reduction holds for all separations incl. refining, pulp & paper')
    for region, kind, scope, year, c, src, _ in E_SUB:
        if kind == 'pharma':
            result('C_pharma', region, scope, year, (c, c, c), SEP_SHARE['pharma'], R['pharma'],
                   'E_pharma x s_pharma x r_pharma', f"{src}; {SEP_SHARE['pharma'][3]}",
                   'separation share is an estimate; EU and India statistics have no pharma split')
        else:
            result('D_synthetic_organic', region, scope, year, (c, c, c), SEP_SHARE['chem'], R['synthetic'],
                   'E_synthetic x s_chem x r_synthetic', f"{src}; {SEP_SHARE['chem'][3]}",
                   'proxy for fine/synthetic organic chemical manufacturing')

    r_all = f"{100 * R['all']['mean']:.1f} +/- {100 * R['all']['sd']:.1f} %"
    for item, ver, finding in REVIEW:
        add(section='review', item=item, scope=ver, note=finding.format(r_all=r_all))

    cols = ['section', 'item', 'region', 'scope', 'year', 'central', 'sd_model', 'low', 'high', 'unit', 'formula',
            'sources', 'note']
    df = pd.DataFrame(rows).reindex(columns=cols)
    return df, R


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------
def _n(x, nd=0):
    return '' if pd.isna(x) else f'{x:,.{nd}f}'


def report(df, R, suffix, csv_name):
    sav = df[df['section'] == 'result_savings']
    sep = df[df['section'] == 'result_separation_energy'].set_index(['item', 'region'])['central']
    L = [f'# National energy savings from membrane separations ({suffix})', '',
         f'Generated by `appdata_national_energy.py`; values in `{csv_name}`. Sources accessed {ACCESSED}.', '',
         '## Method', '',
         '`savings = E_scope x s_sep x r`', '',
         '- **E_scope**: energy use of the scope (PJ/yr). Feedstock (non-energy use) is excluded, since separations do not '
         'consume it.',
         '- **s_sep**: share of that energy used by separations (literature).',
         '- **r**: mean energy reduction of nanofiltration vs extraction-evaporation from this project (`avg_e_win`, records '
         'where both are feasible), mean over dataset pairs, computed on each replicate.', '',
         'Methods:', '',
         '- **A (recommended)**: chemical industry, `E_chem x s_chem x r_all`.',
         '- **B**: all separations in the economy, `E_national x s_national x r_all`. Upper scenario: assumes the project '
         'reduction also holds for refining, pulp & paper, etc.',
         '- **C**: pharmaceutical manufacturing, `E_pharma x s_pharma x r_pharma` (r from the FDA API pairs).',
         '- **D**: synthetic organic chemicals, `E_synthetic x s_chem x r_synthetic` (r from the USPTO product pairs).', '',
         'Uncertainty: **sd_model** propagates the replicate SD of r (model-input uncertainty from rejection, solubility and '
         'partition sampling). **low/high** combine the low/high energy and separation-share inputs with the lowest/highest '
         'per-pair mean reduction. The replicate SD is small; the spread between separation types (pairs) dominates.', '',
         '## Energy reduction from this project', '',
         '| Group | Mean r (%) | Replicate SD (pp) | Per-pair min-max (%) | Between-pair SD (pp) | Pairs |',
         '|---|---|---|---|---|---|']
    for k, r in R.items():
        L.append(f"| {r['desc']} | {100 * r['mean']:.1f} | {100 * r['sd']:.2f} | {100 * r['lo']:.1f}-{100 * r['hi']:.1f} | "
                 f"{100 * r['pair_sd']:.1f} | {r['n_pairs']} |")
    L += ['', '## Separation shares', '', '| Share | Central | Range | Sources | Basis |', '|---|---|---|---|---|']
    for k, (c, lo, hi, src, note) in SEP_SHARE.items():
        L.append(f'| s_{k} | {100 * c:.1f} % | {100 * lo:.0f}-{100 * hi:.0f} % | {src} | {note} |')
    L += ['', '## Energy inputs (PJ/yr)', '', '| Item | Region | Scope | Year | Central | Range | Sources | Note |',
          '|---|---|---|---|---|---|---|---|']
    for _, x in df[df['section'] == 'input_energy'].iterrows():
        rng = '' if pd.isna(x['low']) or x['low'] == x['high'] else f"{_n(x['low'])}-{_n(x['high'])}"
        L.append(f"| {x['item']} | {x['region']} | {x['scope']} | {'' if pd.isna(x['year']) else x['year']} | "
                 f"{_n(x['central'])} | {rng} | {'' if pd.isna(x['sources']) else x['sources']} | "
                 f"{'' if pd.isna(x['note']) else x['note']} |")
    L += ['', '## Results: energy savings (PJ/yr)', '',
          'central +/- sd_model [low-high]; separation energy (central) in the last column.', '',
          '| Method | Region | Year | Savings | Separation energy |', '|---|---|---|---|---|']
    for _, x in sav.iterrows():
        L.append(f"| {x['item']} | {x['region']} | {x['year']} | {_n(x['central'])} +/- {_n(x['sd_model'], 1)} "
                 f"[{_n(x['low'])}-{_n(x['high'])}] | {_n(sep[(x['item'], x['region'])])} |")
    L += ['', 'Notes: India method A is an underestimate (electricity not allocated to the sector). China method A uses a '
          '40-60 % feedstock share of the NBS sector total. The pharma separation share is an estimate, not a literature '
          'value; EU and India report no pharma split. Saudi Arabia has no chemical-sector data (method B only).', '',
          '## Review of versions 1 and 2 and of the manuscript paragraph', '', '| Item | Version | Finding |', '|---|---|---|']
    for _, x in df[df['section'] == 'review'].iterrows():
        L.append(f"| {x['item']} | {x['scope']} | {x['note']} |")
    L += ['', '## Sources', '']
    L += [f'- **{k}**: {v}' for k, v in SOURCES.items()]
    L += ['', f'- **project**: `{STAT_DIR}uncertainty_replicates_by_combo{suffix}.csv` (column `avg_e_win`), built by '
          '`appdata_vis_common.uncertainty_statistics` from the TEA results.', '',
          'Unit conversions: 1 TBtu = 1.055056 PJ; 1 quad = 1,055.056 PJ; 1 Mtce = 29.3076 PJ; 1 Mtoe = 41.868 PJ.', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--suffix', default='_10_to_100', help='TEA suffix of the replicate statistics')
    suffix = ap.parse_args().suffix
    df, R = build(suffix)
    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = f'{OUT_DIR}national_energy_savings{suffix}.csv'
    md_path = f'{OUT_DIR}national_energy_savings_report{suffix}.md'
    df.round(2).to_csv(csv_path, index=False)
    with open(md_path, 'w') as f:
        f.write(report(df, R, suffix, os.path.basename(csv_path)))
    print(f'{csv_path}\n{md_path}')
    for _, x in df[df['section'] == 'result_savings'].iterrows():
        print(f"{x['item']:28s} {x['region']:13s} {x['central']:8.0f} +/- {x['sd_model']:5.1f} "
              f"[{x['low']:.0f}, {x['high']:.0f}] PJ/yr")


if __name__ == '__main__':
    main()
