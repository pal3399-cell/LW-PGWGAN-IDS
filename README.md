# LW-PGWGAN-IDS

Code and results for the paper **"LW-PGWGAN-IDS: A Validated Open-Set Intrusion Detection Framework for IoT
Networks with Pseudo-Zero-Day Rule Selection and Progressive WGAN Augmentation"**
by Tanush Varshney, Pallavi Pallavi and Praneet Saurabh (Manipal University Jaipur), submitted to *IEEE Access*.

## Contents
- `prep.py`: leakage-aware, service-aware preprocessing of IoT-23, UNSW-NB15, ToN-IoT and Edge-IIoTset.
- `run_*.py`: experiments (baselines, closed-world method, zero-day method, ablations, published protocols).
- `report_*.py`, `fig_*.py`: tables and figures of the manuscript.
- `results/`: raw per-seed result files behind every number in the paper.

The datasets are **not** included (their licences do not allow redistribution). Download them from their
official sources listed below and place them in `./data/`.

## Installation
```
pip install -r requirements.txt
```

## Reproducing the final manuscript

1. Build the three samples with the leakage-aware, service-aware pipeline of `prep.py`:
   - primary: `CACHE=cache_v4 python prep.py iot23 unsw ton edge`
   - confirmation: `CACHE=cache_v4_fresh SPLIT_SEED=1 SAMPLE_SEED=1 python prep.py iot23 unsw ton edge`
   - large: `CACHE=cache_v4_full N_TOTAL=200000 python prep.py iot23 unsw ton edge`
2. `drive_v4.sh` runs every experiment of the main text: the baselines (`run_sota.py`), the closed-world method
   (`run_v31.py`; ten seeds on the primary split, five on the confirmation split, three on the large samples),
   the zero-day method with pseudo-zero-day rule selection (`run_v32_zero.py`; five seeds per split), the
   rule-selection ablation (`run_v31_zero_abl.py`) and the two replicated published protocols
   (`run_published_v4.py`: ToN-IoT, Shaikhanova et al.; Edge-IIoTset, Alzighaibi et al.; three seeds).
3. Leakage ablation for Edge-IIoTset (Section 5.6): `CACHE=cache_leak_opts EDGE_WITH_OPTS=1 python prep.py edge`,
   then `python leak_tcpoptions.py` (writes `leak_tcpoptions.json`).
4. `CACHE=cache_v4 python efficiency_prop.py` measures the inference cost of the deployed detector.
5. `python report_final.py <out>` writes the tables of the main text and `summary_final.json`;
   `SETTING=primary|confirm|large python fig_final.py` writes the figures. `rename_tables.py` sets the method names.

Every script skips runs whose result file already exists. Result files of the manuscript: `results/v4/primary`,
`results/v4/confirm`, `results/v4/large` (subfolders `sota`, `v31`, `v32`) and `results/v4/published`, plus
`results/summary_final.json`, `results/efficiency_prop.json` and `results/leak_tcpoptions.json`.
`results/earlier_final_design` holds the runs of the same method with the earlier preprocessing (`prep_v3_earlier.py`),
and `results/results5` and `results/results_v2` the initial and intermediate designs (appendix).
All paths are relative to this folder; run the scripts from here, or set `RESDIR`, `CACHE` and the other environment variables to relocate them.

### Pipeline changes in the final version
- Source ports (IoT-23 `id.orig_p`), TCP sequence numbers (UNSW-NB15 `stcpb`, `dtcpb`) and the Edge-IIoTset
  `tcp.options` field (raw TCP timestamps that identify sessions) are removed.
- Destination ports below 49152 that recur in at least max(30, 0.2%) of the records are kept as service indicators.
- URI, query, DNS, TLS and payload strings (ToN-IoT, Edge-IIoTset) are encoded as hashed character 2-4-grams reduced
  by a truncated SVD fitted on training rows only, plus length and non-empty flags.

## Development history (earlier designs, appendix of the manuscript)

# LW-PGWGAN-IDS experiments

Every table and figure in Section 4 of the manuscript is produced by these scripts, and the raw
per-seed results of the reported runs are in `results/`.

## Data (four public datasets)

| Dataset | File used | Where it came from | SHA-256 |
|---|---|---|---|
| IoT-23 | `iot23_clean.parquet` (cleaned 717,667-flow subset of the Stratosphere Zeek logs) | third-party cleaned subset on GitHub; official source: https://www.stratosphereips.org/datasets-iot23 | `00ce69fe04c1a52201a61f7a22e78497147aafaf3eaccc8626c2f3524e6427cf` |
| UNSW-NB15 | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` (official partitions) | GitHub mirror; official source: https://research.unsw.edu.au/projects/unsw-nb15-dataset | training `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`, testing `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| ToN-IoT | `TON_IoT_Train_Test_Network.csv` (211,043 flows x 44 columns) | GitHub mirror (thawatchai2799/SecurityArchitectureSmartCityIoT); official source: https://research.unsw.edu.au/projects/toniot-datasets | `3019999cb8a94172c2d24bdaa5cec64ffa308768ae3835938b786eb42657405d` |
| Edge-IIoTset | `ML-EdgeIIoT-dataset.csv.gz` (157,800 rows x 63 columns, "Selected dataset for ML and DL") | GitHub mirror (WalijahTariq/FL-XAI-Intrusion-Detection-IIoT); official source: IEEE DataPort, doi:10.21227/mbc1-1h68 | `748539212fbbd5802031858afbd373c1de003454c97e0c0211066ac5abd4e32d` |

Place the files under `./data/` with the paths used in `prep.py`. Before submission, download the
official releases and check that the hashes (or at least the row counts) match.

## Running

All commands are run from this folder.

1. `python prep.py` builds the cached, preprocessed datasets in `./cache/`. For each dataset it:
   - removes identifier, payload and free-text fields and exact duplicates;
   - for Edge-IIoTset, canonicalises the `0`/`0.0` placeholder and screens for leaking columns;
   - draws a stratified sample of about 30k records, with at least 400 per class where available;
   - one-hot encodes categorical fields, applies log1p, standardizes, and removes collinear features;
   - makes one stratified 70/15/15 split.
2. `python run.py all` trains the generators (JAX) and IDS ensembles for five seeds:
   - the main comparison on all four datasets: no augmentation, LW-PGWGAN-IDS, WGAN-GP, CGAN,
     conditional VAE, ROS, SMOTE, ADASYN and class weighting;
   - on IoT-23 only: Vanilla GAN, the alpha sweep and the ablations;
   - the zero-day protocol on all four datasets;
   - cross-dataset transfer between IoT-23, UNSW-NB15 and ToN-IoT.

   `EPOCHS` (default 100) and `ITERS` in run.py (10) set the training budget.
   If the conditional-VAE baseline diverges, it is retrained once with log-variance clamping and
   gradient clipping. This happened on UNSW-NB15, and is recorded as `stabilized` in the result JSON.
3. `python efficiency.py` measures inference latency, throughput and model size (IoT-23, seed 42),
   and the per-member macro-F1 on every dataset.
4. `python report.py` writes `tables/*.tex` and `figures/*.pdf` into the manuscript folder (`../..`).
5. LW-PGWGAN-IDS v2 (Sections 3.4 and 4.5):
   - `python diagnosis.py iot23 unsw ton edge` runs the data-scarcity diagnosis (validation only).
   - `python run_v2.py` runs v2 closed-world and zero-day for five seeds (results in `results_v2/`).
     The v2 generator is in `plus.py` (`GANPlus`).
   - `python run_sota.py` runs the XGBoost and LightGBM detectors (results in `results_sota/`).
   - `python report_v2.py` writes the diagnosis, v2 and state-of-the-art tables.
   v2's design was fixed on validation data before any test evaluation.
6. LW-PGWGAN-IDS v3 (Sections 3.5 and 4.6). Library code is in `v3lib.py` (`BoostEnsemble`, `BaggedBoost`,
   out-of-fold logit adjustment, bootstrap test for augmentation).
   - `python run_v31.py` runs v3 in the closed world for five seeds (results in `results_v31/main_*.json`).
     `run_v3.py` is the earlier variant without bagging and with the fixed 0.2-point threshold, kept for reference.
   - `python run_v32_zero.py` runs v3 in the zero-day setting with the rule selected on two pseudo-zero-days
     (results in `results_v32/`). `run_v3_zero.py` and `run_v31_zero.py` are the earlier variants
     (fixed rules; one pseudo-zero-day).
   - `python run_v31_zero_abl.py` runs the ablation: the same rule selection for detectors trained without
     generated unknowns (`results_v31/zeroabl_*.json`).
   - `python run_published_ton.py 42` replicates the split of Shaikhanova et al. (Sensors 2025) on the full
     ToN-IoT file (`results_v31/published_ton_42.json`).
   - `python report_v3.py <manuscript folder>` writes the v3 tables and `summary_v3.json`.
   - `devscripts/` holds the validation-only development scripts (half A of the validation split for
     selection, half B for scoring); they never read the test split.
   - `python fig_v3.py <manuscript folder>` draws the figures of the proposed method (`figures/prop_*.pdf`).
   - `python rename_tables.py <manuscript folder>/tables` applies the design names used in the manuscript
     (initial design, intermediate design, Proposed Work); run it after the three report scripts.
   `report.py` needs `RESDIR=results5` for the final runs of the initial design.
   All result paths are relative to this folder.

Hardware and software used for the reported results: a 2-vCPU Intel Xeon at 2.1 GHz with 7 GB RAM
and no GPU; Python 3.13, JAX 0.12, Optax 0.2.9, scikit-learn 1.9.1, imbalanced-learn 0.14.2 and
NumPy 2.5. A full run takes about 3 hours on this machine.

Requirements: numpy, pandas, scikit-learn, imbalanced-learn, scipy, matplotlib, jax, optax, pyarrow, xgboost (3.4), lightgbm (4.7).

## Added in this revision
- `run_imb_v4.py`: eight imbalance-handling methods feeding the XGBoost baseline on the final pipeline
  (`CACHE=cache_v4 python run_imb_v4.py`; results in `results/v4/primary/imb`), summarised by `report_imb.py`
  (Table `imbalance_final`, Figure `final_imbalance`, Table `train_time_final`, `imb_summary.json`).
- `diag_v4.py`: minority-reduction and confusion diagnosis on the final pipeline (`diag_v4.json`, Table `diag_final`).
- The paper is split into `main.tex` and `supplement.tex` (development history); compile the supplement and the main
  paper alternately twice so that the cross-references (`xr-hyper`) resolve.
- `fig_cm.py`: row-normalised confusion matrices of the proposed method (primary split, ten seeds; `cm_summary.json`).
