# meprom-apps
Repository for techno-economic and sustainability screening in membrane science.

This codebase is released to complement the manuscript "Cross-domain discovery of energy-efficient separations through machine learning and techno-economic optimization". The manuscript is currently under peer review. The DOI number will be referenced here upon publication.

This repository contains code to reproduce the analysis presented in the manuscript.

## Installation

The codebase was developed and tested on **Linux**. To ensure reproducibility, all required dependencies are included in the provided `.yml` files.
Environments (Linux):
- For techno-economic simulations: `env/teaenv.yml`
- For optimization: `env/optienv.yml`

To set up the environment, first ensure that [Conda](https://docs.conda.io/en/latest/) is installed. Then, create the environment using:

```bash
conda env create -f env/teaenv.yml
```

Check available environments:
```bash
conda env list
```

Activate the environment with:
```bash
conda activate meprom-tea
```
The environment includes all necessary Python packages and versions used in development and testing. If you encounter any issues with package versions, running `conda env update -f env/teaenv.yml` may help.

## Scripts
`python appdata_sampler.py`: This script contains the logic for separations sampling.
`python appdata_tea.py`: Performs the techno-economic calculations on sampled separations.
`python appdata_stat.py`: Generates statistics from techno-economic results.
`python appdata_national_mapping.py`: Performs further sustainability and cost analysis based on national carbon footprint and cost data.

## Dataset and results
Folder for results:
Techno-economic results: results_appdata/tea
Retrosynthesis results: data/appdata/retro
Predicted impurities: data/appdata/fda_impurities and data/appdata/uspto_impurities