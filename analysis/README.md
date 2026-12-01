# PERISCAN: Code Availability and Figure/Table-to-Code Mapping

## Repositories
- **GitHub**: https://github.com/bei-lab/Periscan
- **Code Ocean**: https://codeocean.com/capsule/3575314/

## Overview of Analysis Scripts
1. **`Single-cell_data_pre-process.sh`**
   - *Stage 1*: Cell Ranger alignment and UMI counting
   - *Stage 2*: Seurat QC, SoupX ambient RNA removal, DoubletFinder doublet filtering
   - *Stage 3*: Scanpy normalization, Harmony batch correction, UMAP, and Leiden clustering
2. **`Cohort_Autoannotation_cell_proportion_analysis.sh`**
   - *Step 1*: Clinical cohort balance (Welch t-test & Monte Carlo Fisher exact test)
   - *Step 2*: CellTypist model training (800/200 donor split, 5-fold donor CV) & full-cohort inference
   - *Step 3*: Cell-type proportion differential abundance (Propeller / limma)
3. **`PERISCAN-I_interpretation_analysis.sh`**
   - *Step 1*: Cohen's d effect size (d1: Cancer vs HC, d2: Cancer vs AD), shared signature identification, cell-level and pseudobulk signature scoring
   - *Step 2*: Covariate-adjusted differential analysis (R limma; Age, Sex, BMI, Smoking)
4. **`PERISCAN-II_interpretation_analysis.sh`**
   - *Step 1*: Direction-aware one-vs-rest intra-cancer Cohen's d screening across 9 cell types
   - *Step 2*: GOBP pathway activity scoring on stratified subsamples
   - *Step 3*: PAAD pseudobulk patient-level consistency (bootstrap) & clinical-stage Fisher exact test
5. **PERISCAN Core Classifier (`periscan/detection_model.py`, `detection.py`, `origin_model.py`, `origin.py`)**
   - Model training, 5-fold CV, held-out test evaluation, external benchmarking, subgroup stratification, and ablation analyses
6. **`reproduce_tables.sh`**
   - Rebuilds Table 1 (PERISCAN-I) and Table 2 (PERISCAN-II) as Excel files from the test-set predictions (`predictions/PERISCAN-I_test_predictions.csv`, `predictions/PERISCAN-II_test_predictions.csv`; the PERISCAN-II file holds the 386 test samples not called Unknown); run `bash reproduce_tables.sh`, outputs `table_output/Table1.xlsx` and `table_output/Table2.xlsx`. Bootstrap CIs use 1,000 stratified replicates with a fixed seed, so they may differ slightly from the published intervals; all other values are reproduced exactly.

## Figure and Supplementary Table-to-Code Mapping

| Figure / Table | Analysis / Content | Corresponding Script | Script Location |
| :--- | :--- | :--- | :--- |
| Figure 2A, C | PBMC single-cell atlas (7,620,868 cells, 2,030 donors), UMAP embedding, and annotated cell-type counts | Single-cell_data_pre-process.sh (Stages 1–3); Cohort_Autoannotation_cell_proportion_analysis.sh (Step 2) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 2B | Comparison of demographic and clinical characteristics between training (n=1,437) and test (n=593) sets (Welch t-test & Monte Carlo Fisher exact test) | Cohort_Autoannotation_cell_proportion_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 2D–E | Cancer-associated differences in peripheral immune-cell proportions (Cancer vs HC, AD vs HC, Cancer vs AD) in training and test sets (Propeller / limma) | Cohort_Autoannotation_cell_proportion_analysis.sh (Step 3) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 3A–E | PERISCAN-I classification performance in held-out test set (ROC/AUC, confusion matrix, class probabilities) and external benchmarking | periscan/detection_model.py; periscan/detection.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Figure 3F–I | PERISCAN-II cancer tissue-of-origin performance in held-out test set (overall, ranked top-1/top-3, and stage-stratified) | periscan/origin_model.py; periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Table 1 | PERISCAN-I disease-status classification performance in the held-out test set (n=593): sensitivity, specificity and AUC by class and cancer type | reproduce_tables.sh (input: predictions/PERISCAN-I_test_predictions.csv) | GitHub (https://github.com/bei-lab/Periscan) |
| Table 2 | PERISCAN-II cancer tissue-of-origin performance in the held-out test set (n=386 after excluding Unknown calls): top-1 sensitivity, specificity, AUC and top-2/top-3 sensitivity by cancer type | reproduce_tables.sh (input: predictions/PERISCAN-II_test_predictions.csv) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 4A–B | Contribution of clinical covariates to PERISCAN-I and PERISCAN-II classification performance | periscan/detection.py; periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Figure 4C–G | Cell-number ablation (PERISCAN-I & II), gene-feature ablation (PERISCAN-I), reduced-input outcomes, and external benchmarking | periscan/detection.py; periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Figure 5A | PERISCAN-I-derived systemic cancer-specific signature scores across disease states (Cancer, AD, HC) | PERISCAN-I_interpretation_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 5B | Signature/pathway-score differences between cancer and healthy controls (covariate-adjusted) | PERISCAN-I_interpretation_analysis.sh (Steps 1–2) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 5C | Pseudobulk expression patterns of global cancer-specific signature genes (covariate-adjusted limma) | PERISCAN-I_interpretation_analysis.sh (Steps 1–2) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 5D | Cancer-type-specific gene features across 9 immune-cell populations (one-vs-rest intra-cancer Cohen's d) | PERISCAN-II_interpretation_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 5E | Cancer-type-specific GOBP pathway activity profiles across immune-cell populations | PERISCAN-II_interpretation_analysis.sh (Step 2) | GitHub (https://github.com/bei-lab/Periscan) |
| Figure 5F | PAAD-specific signature genes derived from PERISCAN-II across immune-cell populations | PERISCAN-II_interpretation_analysis.sh (Steps 1 & 3) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 2D–E | Single-cell data quality metrics and distribution of disease groups within the PBMC atlas | Single-cell_data_pre-process.sh (Stages 2–3) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 2G | Concordance between manual and CellTypist automated cell-type annotations (n=200 held-out test donors; 5-fold donor CV) | Cohort_Autoannotation_cell_proportion_analysis.sh (Step 2) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 2H–I | Covariate-adjusted differences in peripheral immune-cell composition across disease groups (Propeller / limma) | Cohort_Autoannotation_cell_proportion_analysis.sh (Step 3) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 3A–E, G–K | Cohort partitioning (70:30 split), cell-type selection, PERISCAN-I training performance, PERISCAN-II entropy uncertainty, age/sex-stratified performance, and cell-type/architecture ablations | periscan/detection_model.py; periscan/detection.py; periscan/origin_model.py; periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Extended Data Figure 3F | Cancer-type-specific differentially expressed gene features across immune-cell populations | PERISCAN-II_interpretation_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 4A | Association between PERISCAN-I gene importance and transcriptomic effect size (Cohen's d1/d2) | PERISCAN-I_interpretation_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 4B–C | Cancer-specific upregulation signature scores across immune cell types and malignancies | PERISCAN-I_interpretation_analysis.sh (Step 1) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 4D | Recurrence of signature genes across immune-cell populations and covariate-adjusted cancer-vs-control comparisons | PERISCAN-I_interpretation_analysis.sh (Steps 1–2) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 5A | Cancer-specific GOBP pathway activity profiles across immune-cell populations | PERISCAN-II_interpretation_analysis.sh (Step 2) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 5B | PAAD-associated signature genes in naive B cells and monocytes | PERISCAN-II_interpretation_analysis.sh (Steps 1 & 3) | GitHub (https://github.com/bei-lab/Periscan) |
| Extended Data Figure 5C | PAAD-associated gene-expression effects (bootstrap 95% CI) and clinical-stage distributions (Fisher exact test, BH FDR) | PERISCAN-II_interpretation_analysis.sh (Step 3) | GitHub (https://github.com/bei-lab/Periscan) |
| Supplementary Table 8 | PERISCAN-I and PERISCAN-II sensitivity stratified by cancer type and TNM stage | periscan/detection.py; periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Supplementary Table 9 | PERISCAN-I performance across demographic subgroups (age and sex) | periscan/detection.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Supplementary Table 10 | PERISCAN-II performance stratified by cancer type and age group | periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Supplementary Table 11 | PERISCAN-II performance stratified by cancer type and sex | periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
| Supplementary Table 12 | PERISCAN-II performance stratified by cancer type, age group, and sex | periscan/origin.py | GitHub (https://github.com/bei-lab/Periscan) & Code Ocean (https://codeocean.com/capsule/3575314/) |
