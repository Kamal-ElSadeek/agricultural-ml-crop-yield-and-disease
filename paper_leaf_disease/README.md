# Paper 2 — Backbone or Fine-Tuning? A Leakage-Controlled Comparison of Frozen and Fine-Tuned Networks for Leaf-Disease Classification

K. Mohamed, A. Alsirafy, M. K. Habib — Robotics, Control and Smart Systems, The American University in Cairo.

This folder preserves the code, run outputs and executed notebooks behind the reported results. The manuscript and supplement texts are not included. Paths reflect the original execution environment. Users wishing to rerun the code should update these paths to match their local setup.

Images are not included; the manifests give each image's source path, SHA-256 checksum and dHash. The notebooks were run on one workstation (Windows 11, Quadro RTX 6000, Intel Xeon Gold 6136, conda environment `agri`, TensorFlow 2.10.1) from `C:\Users\AUC\Documents\Kamal\codeAgri`, which is the `PROJECT_ROOT` set in `08_code/paper2_common.py`. The notebooks and most scripts read and write paths under that folder and will not run elsewhere without changing them.

## Folder contents

| Folder | Original run-output folder | Contents |
|---|---|---|
| `01_manifest_and_duplicates` | `outputs_r9` | Per-dataset manifests (path, label, SHA-256, dHash, duplicate group, test fold per seed), duplicate groups, dHash threshold sweep, PlantDoc official-split check |
| `02_confirmatory_pp2020` | `outputs_r11` | Plant Pathology 2020: analysis plan (`preregistration.json`, internal dated file), folds, per-fold results, prediction files |
| `03_A_ladder_nested_leakage` | `outputs_r10` | Pipeline A (L0), ladder L1–L3, nested selection, rice leakage control, timing logs, prediction files |
| `04_B_finetuned` | `outputs_r3b` | Pipeline B fine-tuned (L5): per-fold results, per-class metrics, prediction files |
| `05_B_frozen` | `outputs_r3b_frozen` | Pipeline B with frozen backbone (L4) |
| `06_statistics_tables_figures` | `outputs_r12` | Paired tests, summaries, confusion matrices, cost tables, figures |
| `07_second_review_checks` | `outputs_r13` | L4/L5 split-membership hashes, seed table, first duplicate-sensitivity run (superseded by folder 11) |
| `08_code` | notebooks folder | `paper2_common.py`; notebooks R3 (lab, frozen), R9–R14; the fold-creation notebooks `Paper2_A_folds_and_edge_export.ipynb` and `Paper2_A_R7_cassava_plantdoc.ipynb`; overnight runner and progress monitor (`.bat`, `.ps1`); earlier copies of `compute.py` and `make_figs3.py` |
| `09_executed_notebooks` | `executed` | Executed notebooks with their saved outputs (list below) |
| `10_run_logs` | `logs` | Overnight run logs |
| `11_third_review` | `outputs_r14` | Duplicate sensitivity in the main Holm families (`dup_sens_*.csv`), `numbers.json`, and `release_extra/` (see below) |
| `12_reproduce` | — | `reproduce.py`, a verification script (below) |
| `13_r15_reruns` | `outputs_r15` | Reruns for the v12 review points (R15): class-balanced head (L3b), frozen 2×2×2 factorial, LP-FT and layer-wise learning-rate-decay fine-tuning, extra Plant Pathology 2020 seeds for L4/L5, embedding-based duplicate check, timing. Notebook and runner in `code/`, executed notebook in `executed/`, per-fold results, analysis and supplement tables, predictions. The extracted feature arrays (`feat/*.npy`, 1.1 GB) and the image contact sheets in `review/` are not included. Stage H (frozen DINOv2) did not complete and is not used. |

### Executed notebooks (`09_executed_notebooks`)

- `Paper2_R9_manifest_and_duplicate_audit_20261019_1507.ipynb` — manifests and duplicate screen
- `Paper2_R10_A_rerun_nested_ladder_leakage_20261020_0941.ipynb` — Pipeline A, ladder L1–L3, nested selection, rice leakage
- `Paper2_R11_confirmatory_PlantPathology2020_20261020_0941.ipynb` — Plant Pathology 2020
- `Paper2_R12_statistics_tables_figures_20261020_0941.ipynb` — statistics, tables, figures
- `Paper2_R3_PipelineB_shared_folds_executed.ipynb` — Pipeline B fine-tuned (L5) on the shared folds
- `Paper2_R3_frozen_ConvNeXt_control_executed.ipynb` — L4 (frozen backbone) on the field datasets
- `Paper2_R3_frozen_control_lab_20261019_1936.ipynb`, `..._20261020_0941.ipynb` — L4 on the laboratory datasets (two runs)
- `Paper2_R14_third_review_checks_executed.ipynb` — duplicate sensitivity in the main Holm families, PP2020 checksum, release build
- `Paper2_PipelineA_codeAgri_executed_superseded.ipynb` — earlier Pipeline A results notebook; its results are superseded by R10 and are kept for provenance

Not included: executed copies of R13 and of the two fold-creation notebooks are kept on the lab workstation; R13's outputs are in folder 07 and the resulting folds are in the manifests of folder 01.

### Authoritative files

| Item | File |
|---|---|
| Every number computed from folders 01–11 (results through the third review) | `11_third_review/numbers.json` |
| R15 results (v12 review points) | `13_r15_reruns/ANSWERS.md` (summary), `13_r15_reruns/analysis/`, `13_r15_reruns/supplement/`, `13_r15_reruns/results_per_fold.csv` |
| Statistics script | `11_third_review/release_extra/compute.py` (`python compute.py <folder with outputs_r* subfolders> [output.json]`) |
| Duplicate-threshold sensitivity (Table S14) | `11_third_review/dup_sens_tests.csv`, `dup_sens_removed.csv`, `dup_sens_per_fold.csv`, produced by `08_code/Paper2_R14_third_review_checks.ipynb` |
| Visual duplicate audit (Table S2b) | `11_third_review/release_extra/dup_audit.csv` — 284 entries, 254 distinct pairs; `same_pair_as` flags the 30 repeats |

Superseded and kept for the record: `07_second_review_checks/dup_sensitivity_tests.csv` (per-comparison Holm families), `11_third_review/release_extra/dup_sens.py`, and the older `compute.py` in `08_code`.

## Verification script

`12_reproduce/reproduce.py` checks the saved results without images or a GPU. Run it from this folder with Python 3.9+ and `numpy`, `pandas`, `scipy` and `opencv-python-headless`:

    python 12_reproduce/reproduce.py

It (1) checks every file against `SHA256SUMS.txt`; (2) checks every benchmark prediction file against its manifest (test rows of that seed and fold, labels); (3) copies the CSVs into a `_layout/` folder with the `outputs_r*` names the scripts expect; (4) reruns `compute.py` and compares every value with `11_third_review/numbers.json`; and (5) recomputes the duplicate-threshold sensitivity and compares it with `11_third_review/dup_sens_tests.csv`. It prints `ALL CHECKS PASSED` when everything matches. It does not retrain any model.

## Prediction files

`.npz` files (folders 02–05 and `13_r15_reruns/predictions`) with `idx` (row in the manifest), `y` (label index into the sorted class names), `prob` (class probabilities, float16) and `classes`.
