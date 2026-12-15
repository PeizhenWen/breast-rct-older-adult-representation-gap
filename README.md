# Older-Adult Eligibility, Representation, and Treatment Outcomes in Phase III Breast Cancer Trials

Statistical analysis pipeline, visualization scripts, and aggregate numeric summaries supporting the study above, constructed from publicly available data sources.

## Contents

### `code/`
- `code/generate_all_figures.py`
- `code/run_master_analysis.py`
- `code/run_r_crosscheck.R`
- `code/step0b_fetch_augmented_data.py`
- `code/step0c_download_and_index_fda_pdfs.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/fda_pdf_exact_tables.txt`
- `results/fda_pdf_raw_excerpts.txt`
- `results/fda_pdf_targeted_audit.txt`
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

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
