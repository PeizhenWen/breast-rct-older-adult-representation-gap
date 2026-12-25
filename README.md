# Older-Adult Eligibility, Representation, and Treatment Outcomes in Phase III Breast Cancer Trials

Reproducible Python (3.10) and R (4.5.3) analytical pipeline, independent full-precision R cross-verification (`digits = NA`), vector figure-generation code, and frozen aggregate outputs auditing older-adult eligibility restrictions, enrollment representation against WHO/IARC GLOBOCAN 2024 v1.1, pivotal US FDA efficacy and toxicity subgroup outcomes (20 Phase III trials plus 1 pivotal randomized Phase II trial with Phase III-only sensitivities), and real-world eligibility relaxation across SCAN-B, METABRIC, and MSK-CHORD cohorts.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/generate_all_figures.py`
- `code/run_master_analysis.py`
- `code/run_r_crosscheck.R`
- `code/step0b_fetch_augmented_data.py`
- `code/step0c_download_and_index_fda_pdfs.py`

### `results/`
- `results/master_results.json`
- `results/pillar1_annual_its_2010_2025.csv`
- `results/pillar1_ctgov_its_2010_2025.csv`
- `results/pillar2_ctgov_cat65_trials.csv`
- `results/pillar2_globocan_ppr_matrix.csv`
- `results/pillar3_fda_efficacy_trials.csv`
- `results/pillar3_fda_toxicity_trials.csv`
- `results/pillar4_metabric_clean.csv`
- `results/pillar4_mskchord_clean.csv`
- `results/pillar4_relaxation_simulation.csv`
- `results/pillar4_scanb_clean.csv`
- `results/r_crosscheck_results.json`
- `results/stats_ledger.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Public Data Access

All analyses rely exclusively on open-access public sources: ClinicalTrials.gov API v2, US FDA Drugs@FDA reviews and openFDA product labels, WHO/IARC GLOBOCAN 2024 v1.1, and public cBioPortal / Mendeley Data breast cancer cohorts (SCAN-B, METABRIC, MSK-CHORD).

## Reproduction

1. Install Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify SHA-256 integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
3. Execute the analytical, independent R 4.5.3 cross-verification, and figure-generation scripts in order:

```bash
python code/step0b_fetch_augmented_data.py
python code/step0c_download_and_index_fda_pdfs.py
python code/run_master_analysis.py
Rscript code/run_r_crosscheck.R
python code/generate_all_figures.py
```

## License

Released under the MIT License (see `LICENSE`).
