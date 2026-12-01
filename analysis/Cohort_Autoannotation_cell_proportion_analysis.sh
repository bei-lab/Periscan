#!/usr/bin/env bash
# ==============================================================================
# PERISCAN Pipeline: Cohort Balance, Automated Cell Annotation (CellTypist),
# and Cell Type Proportion Analysis
#
# Description:
#   This shell script implements three sequential analytical stages:
#   Step 1: Clinical Cohort Balance Assessment (R)
#      - Evaluates distributional balance between Training and Validation splits
#        using Welch's t-test (continuous: Age, BMI) and Monte Carlo Fisher's
#        exact test (categorical: Sex, Smoking, Stage).
#      - Exports statistical p-value tables across non-AD cancer types and HC.
#   Step 2: Automated Cell-Type Annotation Model Development & Inference (Python / CellTypist)
#      - Randomly partitions the 1,000 manually annotated reference samples at
#        the donor level into an annotation-training set (80%, n=800) and
#        annotation-test set (20%, n=200).
#      - Performs feature selection on the annotation-training set: union of
#        top 2,000 HVGs and top 150 Wilcoxon DEGs per cell type (stratified
#        subsample <= 3,000 cells/type, logFC > 0.25, delta detection rate > 0.05),
#        excluding mitochondrial (MT-) and ribosomal (RPL/RPS) genes.
#      - Evaluates donor-level 5-fold cross-validation within the training set
#        using an L-BFGS logistic regression classifier (C = 3.0).
#      - Trains the final CellTypist model on the 800 training samples, evaluates
#        cell-level concordance on the 200 held-out test samples, and applies the
#        trained model to all 2,030 study samples to generate standardized labels.
#   Step 3: Cell Type Proportion Differential Abundance Analysis (R / Propeller & Limma)
#      - Fits multivariable linear models on arcsin-square-root transformed
#        cell type proportions (getTransformedProps).
#      - Evaluates three contrasts separately on Training and Validation splits:
#        * Cancer vs. HC (adjusting for Age, Sex, BMI, Smoking)
#        * AD vs. HC (adjusting for Age, Sex)
#        * Cancer vs. AD (adjusting for Age, Sex)
#      - Outputs complete statistical summary tables (logFC, SE, 95% CI, P-value, FDR).
#
# Standardized Input Files (in DATA_DIR):
#   - sample_metadata.csv             : Sample-level clinical characteristics and splits.
#   - pbmc_reference_1000.h5ad        : 1,000 manually annotated reference samples (obs: donor/sample_id, my_annotation).
#   - pbmc_all_2030_samples.h5ad      : Full cohort of 2,030 study samples for standardized inference.
#   - pbmc_cell_metadata.csv.gz       : Single-cell metadata with cell annotations (my_annotation) and sample IDs.
#
# Output Files (in RESULTS_DIR):
#   - Cohort_Balance_Pvalues_Long.csv
#   - Cohort_Balance_Pvalues_Matrix.csv
#   - celltypist_selected_features.csv
#   - celltypist_5fold_cv_metrics.csv
#   - celltypist_test_evaluation_metrics.csv
#   - celltypist_periscan_model.pkl
#   - pbmc_all_2030_predicted_labels.csv.gz
#   - Propeller_stats_Train_Cancer_vs_HC.csv
#   - Propeller_stats_Train_AD_vs_HC.csv
#   - Propeller_stats_Train_Cancer_vs_AD.csv
#   - Propeller_stats_Val_Cancer_vs_HC.csv
#   - Propeller_stats_Val_AD_vs_HC.csv
#   - Propeller_stats_Val_Cancer_vs_AD.csv
# ==============================================================================

set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
RESULTS_DIR="${RESULTS_DIR:-./results}"
N_JOBS="${N_JOBS:-64}"

mkdir -p "${RESULTS_DIR}"

echo "[INFO] ====================================================================="
echo "[INFO] Running Cohort Balance, CellTypist Annotation & Cell Proportion Pipeline"
echo "[INFO] DATA_DIR    : ${DATA_DIR}"
echo "[INFO] RESULTS_DIR : ${RESULTS_DIR}"
echo "[INFO] N_JOBS      : ${N_JOBS}"
echo "[INFO] ====================================================================="

# ==============================================================================
# Step 1: Clinical Cohort Balance Assessment (Train vs. Validation)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STEP 1] Clinical Cohort Balance Assessment (R)"
echo "================================================================================"

Rscript - "${DATA_DIR}" "${RESULTS_DIR}" << 'EOF'
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
results_dir <- args[2]

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(tibble)
})

cat("[INFO] Evaluating baseline clinical balance between Train and Validation splits...
")

meta_file <- file.path(data_dir, "sample_metadata.csv")
if (!file.exists(meta_file)) {
  stop(paste("Required metadata file not found:", meta_file))
}
meta <- read.csv(meta_file, stringsAsFactors = FALSE)

calc_cont_p <- function(df, var_name, split_col) {
  sub_df <- df %>% filter(!is.na(.data[[var_name]]))
  vals_train <- sub_df %>% filter(.data[[split_col]] == "train") %>% pull(.data[[var_name]])
  vals_val   <- sub_df %>% filter(.data[[split_col]] == "val")   %>% pull(.data[[var_name]])
  if (length(vals_train) < 2 || length(vals_val) < 2) return(NA_real_)
  return(t.test(vals_train, vals_val, var.equal = FALSE)$p.value)
}

calc_cat_p <- function(df, var_name, split_col) {
  sub_df <- df %>% filter(!is.na(.data[[var_name]]) & .data[[var_name]] != "")
  tb <- table(sub_df[[var_name]], sub_df[[split_col]])
  if (ncol(tb) < 2 || nrow(tb) < 2) return(NA_real_)
  return(fisher.test(tb, simulate.p.value = TRUE)$p.value)
}

disease_order <- c("BLCA", "CESC", "COAD", "ESCA", "HNSC", "LIHC", "LUCA", "NPC", "PAAD", "STAD", "HC")
vars_to_check <- c("Age", "Sex", "BMI", "Smoking", "Stage")
diseases <- intersect(disease_order, unique(meta$Disease))

results_list <- list()
for (dis in diseases) {
  sub_meta <- meta %>% filter(Disease == dis)
  p_age   <- calc_cont_p(sub_meta, "Age", "split_73")
  p_sex   <- calc_cat_p(sub_meta, "Sex", "split_73")
  p_bmi   <- calc_cont_p(sub_meta, "BMI", "split_73")
  p_smoke <- calc_cat_p(sub_meta, "Smoking", "split_73")
  p_stage <- if (dis == "HC") NA_real_ else calc_cat_p(sub_meta, "Stage", "split_73")

  results_list[[dis]] <- tibble(
    Disease = dis,
    Variable = vars_to_check,
    P_val = c(p_age, p_sex, p_bmi, p_smoke, p_stage)
  )
}

df_res <- bind_rows(results_list)
out_long_csv <- file.path(results_dir, "Cohort_Balance_Pvalues_Long.csv")
write.csv(df_res, out_long_csv, row.names = FALSE)
cat(paste("[INFO] Saved long-format balance p-values to:", out_long_csv, "
"))

pval_mat_df <- df_res %>%
  pivot_wider(names_from = Variable, values_from = P_val) %>%
  select(Disease, all_of(vars_to_check))

out_mat_csv <- file.path(results_dir, "Cohort_Balance_Pvalues_Matrix.csv")
write.csv(pval_mat_df, out_mat_csv, row.names = FALSE)
cat(paste("[INFO] Saved wide-format balance matrix to:", out_mat_csv, "
"))
EOF

# ==============================================================================
# Step 2: Automated Cell-Type Annotation with CellTypist (Python)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STEP 2] CellTypist Reference Training, 5-Fold Donor CV & Full-Cohort Inference"
echo "================================================================================"

python3 - "${DATA_DIR}" "${RESULTS_DIR}" "${N_JOBS}" << 'EOF'
import os
import sys
import numpy as np
import pandas as pd
import scanpy as sc
import celltypist
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import accuracy_score, f1_score

data_dir = sys.argv[1]
results_dir = sys.argv[2]
n_jobs = int(sys.argv[3])

ref_h5ad = os.path.join(data_dir, "pbmc_reference_1000.h5ad")
if not os.path.exists(ref_h5ad):
    print(f"[WARN] Reference AnnData not found at {ref_h5ad}. Skipping Step 2 CellTypist pipeline.")
    sys.exit(0)

print(f"[INFO] Loading 1,000 manually annotated reference samples from: {ref_h5ad}")
adata_ref = sc.read_h5ad(ref_h5ad)

# Identify donor/sample grouping column
donor_col = None
for cand in ["donor_id", "new_sample", "sample_id", "Sample"]:
    if cand in adata_ref.obs.columns:
        donor_col = cand
        break
if donor_col is None:
    raise ValueError("Reference AnnData must contain a donor/sample identifier column in .obs.")

if "my_annotation" not in adata_ref.obs.columns:
    raise ValueError("Reference AnnData must contain manual labels in .obs['my_annotation'].")

# ------------------------------------------------------------------------------
# 2.1 Donor-Level Partitioning: 80% Train (n = 800) / 20% Test (n = 200)
# ------------------------------------------------------------------------------
print(f"[INFO] Partitioning reference samples at donor level ('{donor_col}'): 80% Train / 20% Test...")
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(adata_ref.obs, groups=adata_ref.obs[donor_col]))

train = adata_ref[train_idx].copy()
test = adata_ref[test_idx].copy()

n_train_donors = train.obs[donor_col].nunique()
n_test_donors = test.obs[donor_col].nunique()
print(f"[INFO] Annotation-training set: {n_train_donors} donors ({train.n_obs} cells)")
print(f"[INFO] Annotation-test set    : {n_test_donors} donors ({test.n_obs} cells)")

# ------------------------------------------------------------------------------
# 2.2 Feature Selection on Annotation-Training Set (HVGs + Stratified DEGs)
# ------------------------------------------------------------------------------
print("[INFO] Computing top 2,000 Highly Variable Genes (HVGs) on training set...")
sc.pp.highly_variable_genes(train, n_top_genes=2000, flavor="seurat")
hvg_genes = train.var_names[train.var["highly_variable"]].tolist()

print("[INFO] Performing stratified downsampling (up to 3,000 cells per cell type) for DEG analysis...")
np.random.seed(42)
sub_idx = []
for ct, _ in train.obs["my_annotation"].value_counts().items():
    cells = train.obs_names[train.obs["my_annotation"] == ct].values
    sub_idx.extend(np.random.choice(cells, min(3000, len(cells)), replace=False))

train_deg = train[sub_idx].copy()

print("[INFO] Running Wilcoxon rank-sum test across manually annotated cell types...")
sc.tl.rank_genes_groups(
    train_deg,
    groupby="my_annotation",
    method="wilcoxon",
    pts=True,
    use_raw=False
)

print("[INFO] Filtering DEGs (logFC > 0.25, delta detection rate > 0.05, top 150 per cell type)...")
deg_genes = []
unique_cts = [str(x) for x in train_deg.obs["my_annotation"].dropna().unique()]

for ct in unique_cts:
    df_gene = sc.get.rank_genes_groups_df(train_deg, group=ct)
    filtered = df_gene[
        (df_gene["logfoldchanges"] > 0.25) &
        ((df_gene["pct_nz_group"] - df_gene["pct_nz_reference"]) > 0.05)
    ]
    genes = filtered["names"].head(150).tolist()
    deg_genes.extend(genes)

combined_genes = list(set(hvg_genes + deg_genes))

# Exclude mitochondrial (MT-) and ribosomal (RPL/RPS) genes
selected_genes = sorted([
    g for g in combined_genes
    if not (g.startswith("MT-") or g.startswith("RPL") or g.startswith("RPS"))
])

print(f"[INFO] Total curated feature genes (HVG + DEG union, excluding MT/RPL/RPS): {len(selected_genes)}")
pd.DataFrame({"gene": selected_genes}).to_csv(
    os.path.join(results_dir, "celltypist_selected_features.csv"), index=False
)

# ------------------------------------------------------------------------------
# 2.3 Five-Fold Donor-Level Cross-Validation within Annotation-Training Set
# ------------------------------------------------------------------------------
print("[INFO] Running 5-fold donor-level cross-validation within annotation-training set...")
gkf = GroupKFold(n_splits=5)
cv_records = []

for fold, (cv_tr_idx, cv_va_idx) in enumerate(gkf.split(train.obs, groups=train.obs[donor_col]), start=1):
    cv_train = train[cv_tr_idx, selected_genes]
    cv_val = train[cv_va_idx, selected_genes]

    cv_model = celltypist.train(
        cv_train,
        labels="my_annotation",
        feature_selection=False,
        use_SGD=False,
        solver="lbfgs",
        C=3.0,
        balance_cell_type=True,
        check_expression=False,
        max_iter=500,
        n_jobs=n_jobs
    )

    cv_pred = celltypist.annotate(cv_val, model=cv_model, majority_voting=False)
    y_true = cv_val.obs["my_annotation"].astype(str).values
    y_pred = cv_pred.predicted_labels["predicted_labels"].astype(str).values

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"[INFO]   Fold {fold}: Accuracy = {acc:.4f} | Macro-F1 = {macro_f1:.4f}")
    cv_records.append({
        "Fold": fold,
        "N_Val_Donors": int(cv_val.obs[donor_col].nunique()),
        "N_Val_Cells": int(cv_val.n_obs),
        "Accuracy": acc,
        "Macro_F1": macro_f1
    })

cv_df = pd.DataFrame(cv_records)
cv_out = os.path.join(results_dir, "celltypist_5fold_cv_metrics.csv")
cv_df.to_csv(cv_out, index=False)
print(f"[INFO] 5-fold CV mean accuracy: {cv_df['Accuracy'].mean():.4f} (saved to {cv_out})")

# ------------------------------------------------------------------------------
# 2.4 Final Model Training (800 Samples) & Evaluation on Held-Out Test Set (200 Samples)
# ------------------------------------------------------------------------------
print("[INFO] Training final CellTypist model on all 800 annotation-training samples...")
final_model = celltypist.train(
    train[:, selected_genes],
    labels="my_annotation",
    feature_selection=False,
    use_SGD=False,
    solver="lbfgs",
    C=3.0,
    balance_cell_type=True,
    check_expression=False,
    max_iter=500,
    n_jobs=n_jobs
)

model_path = os.path.join(results_dir, "celltypist_periscan_model.pkl")
final_model.write(model_path)
print(f"[INFO] Saved final CellTypist model to: {model_path}")

print("[INFO] Evaluating final model on held-out annotation-test set (200 samples)...")
test_pred = celltypist.annotate(test[:, selected_genes], model=final_model, majority_voting=False)
y_test_true = test.obs["my_annotation"].astype(str).values
y_test_pred = test_pred.predicted_labels["predicted_labels"].astype(str).values

test_concordance = accuracy_score(y_test_true, y_test_pred)
test_macro_f1 = f1_score(y_test_true, y_test_pred, average="macro")
print(f"[INFO] Held-out test cell-level concordance: {test_concordance * 100:.2f}% | Macro-F1: {test_macro_f1:.4f}")

test_eval_df = pd.DataFrame([{
    "N_Test_Donors": int(n_test_donors),
    "N_Test_Cells": int(test.n_obs),
    "Cell_Level_Concordance": test_concordance,
    "Macro_F1": test_macro_f1
}])
test_eval_out = os.path.join(results_dir, "celltypist_test_evaluation_metrics.csv")
test_eval_df.to_csv(test_eval_out, index=False)
print(f"[INFO] Saved held-out test evaluation metrics to: {test_eval_out}")

# ------------------------------------------------------------------------------
# 2.5 Full-Cohort Inference across All 2,030 Study Samples
# ------------------------------------------------------------------------------
all_h5ad = os.path.join(data_dir, "pbmc_all_2030_samples.h5ad")
if os.path.exists(all_h5ad):
    print(f"[INFO] Applying trained CellTypist model to full study cohort: {all_h5ad}")
    adata_all = sc.read_h5ad(all_h5ad)
    all_pred = celltypist.annotate(adata_all, model=final_model, majority_voting=False)
    pred_df = all_pred.predicted_labels.copy()
    pred_out = os.path.join(results_dir, "pbmc_all_2030_predicted_labels.csv.gz")
    pred_df.to_csv(pred_out, compression="gzip")
    print(f"[INFO] Saved standardized cell-type predictions for all study samples to: {pred_out}")
else:
    print(f"[WARN] Full cohort AnnData not found at {all_h5ad}. Skipping full-cohort inference.")
EOF

# ==============================================================================
# Step 3: Cell Type Differential Proportions via Propeller and Limma (R)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STEP 3] Cell Type Proportion Differential Abundance Analysis (R)"
echo "================================================================================"

Rscript - "${DATA_DIR}" "${RESULTS_DIR}" << 'EOF'
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
results_dir <- args[2]

suppressPackageStartupMessages({
  library(dplyr)
  library(speckle)
  library(limma)
})

meta_file <- file.path(data_dir, "sample_metadata.csv")
if (!file.exists(meta_file)) {
  stop(paste("Required metadata file not found:", meta_file))
}
meta <- read.csv(meta_file, stringsAsFactors = FALSE)

cell_meta_file <- file.path(data_dir, "pbmc_cell_metadata.csv.gz")
if (!file.exists(cell_meta_file)) {
  alt_cell_meta <- file.path(data_dir, "pbmc_cell_metadata.csv")
  if (file.exists(alt_cell_meta)) {
    cell_meta_file <- alt_cell_meta
  } else {
    stop(paste("Required cell metadata file not found:", cell_meta_file))
  }
}

df_cells <- read.csv(cell_meta_file, stringsAsFactors = FALSE)

meta_clean <- meta %>% select(new_sample, split_73) %>% distinct()

df_cells <- df_cells %>%
  left_join(meta_clean, by = "new_sample") %>%
  mutate(
    split_73 = tolower(trimws(split_73)),
    Group3   = case_when(
      Disease == "HC" ~ "HC",
      Disease == "AD" ~ "AD",
      TRUE            ~ "Cancer"
    )
  )

run_propeller_pipeline <- function(sub_df, split_name, target_groups, formula_covs, contrast_str, contrast_name) {
  cat(paste0("
--------------------------------------------------
"))
  cat(paste0("Contrast: ", contrast_name, " | Dataset Split: ", split_name, "
"))
  cat(paste0("Comparison Groups: ", paste(target_groups, collapse = ", "), "
"))
  cat(paste0("Covariates: ", paste(formula_covs, collapse = " + "), "
"))
  cat(paste0("--------------------------------------------------
"))

  subset_cells <- sub_df %>% filter(Group3 %in% target_groups)

  sample_covs <- subset_cells %>%
    group_by(new_sample) %>%
    summarise(
      Group3  = first(Group3),
      Age     = ifelse(all(is.na(Age)), NA_real_, mean(Age, na.rm = TRUE)),
      Sex     = as.factor(first(Sex)),
      BMI     = ifelse(all(is.na(BMI)), NA_real_, mean(BMI, na.rm = TRUE)),
      Smoking = as.factor(first(Smoking)),
      .groups = "drop"
    )

  keep_vars   <- c("new_sample", "Group3", formula_covs)
  sample_covs <- sample_covs[, keep_vars] %>% na.omit()
  sample_covs$Group3 <- factor(sample_covs$Group3, levels = target_groups)

  cat("Sample counts per group after removing missing covariate values:
")
  print(table(sample_covs$Group3))

  if (any(table(sample_covs$Group3) < 2)) {
    warning(paste("Insufficient samples per group for contrast:", contrast_name, "(", split_name, ")"))
    return(NULL)
  }

  subset_cells <- subset_cells %>% filter(new_sample %in% sample_covs$new_sample)

  formula_str <- paste("~ 0 + Group3", if (length(formula_covs) > 0) paste("+", paste(formula_covs, collapse = " + ")) else "")
  cat("Design matrix formula:", formula_str, "
")

  design <- model.matrix(as.formula(formula_str), data = sample_covs)
  colnames(design) <- make.names(colnames(design))

  if (qr(design)$rank < ncol(design)) {
    stop("Design matrix is not full rank. Check for perfect collinearity among covariates.")
  }

  trans_obj <- getTransformedProps(
    clusters  = subset_cells$my_annotation,
    sample    = subset_cells$new_sample,
    transform = "asin"
  )

  if (!is.null(trans_obj$TransformedProps)) {
    props <- trans_obj$TransformedProps
  } else if (!is.null(trans_obj$trans)) {
    props <- trans_obj$trans
  } else {
    stop("Failed to extract transformed proportions from getTransformedProps.")
  }

  all_samples <- as.character(sample_covs$new_sample)
  if (ncol(props) != length(all_samples) && nrow(props) == length(all_samples)) {
    cat("[INFO] Transposing proportion matrix to ensure rows are cell types and columns are samples...
")
    props <- t(props)
  }

  props <- props[, all_samples, drop = FALSE]

  fit_main <- lmFit(props, design)
  contrast_matrix <- makeContrasts(contrasts = contrast_str, levels = design)
  colnames(contrast_matrix) <- contrast_name

  fit_contrast <- contrasts.fit(fit_main, contrast_matrix)
  fit_bayes    <- eBayes(fit_contrast)

  top_res <- topTable(fit_bayes, coef = contrast_name, number = Inf)
  true_celltypes <- rownames(fit_bayes$coefficients)

  sigma_post   <- sqrt(fit_bayes$s2.post)
  stdev_unscal <- fit_bayes$stdev.unscaled[, 1]
  se           <- sigma_post * stdev_unscal
  names(se)    <- true_celltypes

  top_res$CellType <- rownames(top_res)

  stats_df <- top_res %>%
    mutate(
      SE       = se[CellType],
      df_val   = fit_bayes$df.total[match(CellType, true_celltypes)],
      t_crit   = qt(0.975, df = df_val),
      CI_lower = logFC - t_crit * SE,
      CI_upper = logFC + t_crit * SE,
      Sig      = ifelse(adj.P.Val < 0.05, "FDR < 0.05", "Not Sig")
    )

  csv_file <- file.path(results_dir, paste0("Propeller_stats_", split_name, "_", contrast_name, ".csv"))
  write.csv(stats_df, csv_file, row.names = FALSE)
  cat(paste("[INFO] Successfully saved statistical results to:", csv_file, "
"))

  return(stats_df)
}

run_full_analysis <- function(df_split, split_name) {
  available_groups <- unique(df_split$Group3)

  # Contrast 1: Cancer vs HC (Fully adjusting for Age, Sex, BMI, Smoking)
  if ("Cancer" %in% available_groups && "HC" %in% available_groups) {
    run_propeller_pipeline(
      sub_df        = df_split,
      split_name    = split_name,
      target_groups = c("HC", "Cancer"),
      formula_covs  = c("Age", "Sex", "BMI", "Smoking"),
      contrast_str  = "Group3Cancer - Group3HC",
      contrast_name = "Cancer_vs_HC"
    )
  }

  # Contrast 2: AD vs HC (Adjusting for Age, Sex due to unavailable BMI/Smoking for AD)
  if ("AD" %in% available_groups && "HC" %in% available_groups) {
    run_propeller_pipeline(
      sub_df        = df_split,
      split_name    = split_name,
      target_groups = c("HC", "AD"),
      formula_covs  = c("Age", "Sex"),
      contrast_str  = "Group3AD - Group3HC",
      contrast_name = "AD_vs_HC"
    )
  }

  # Contrast 3: Cancer vs AD (Adjusting for Age, Sex due to unavailable BMI/Smoking for AD)
  if ("Cancer" %in% available_groups && "AD" %in% available_groups) {
    run_propeller_pipeline(
      sub_df        = df_split,
      split_name    = split_name,
      target_groups = c("AD", "Cancer"),
      formula_covs  = c("Age", "Sex"),
      contrast_str  = "Group3Cancer - Group3AD",
      contrast_name = "Cancer_vs_AD"
    )
  }
}

cat("
==================== Running Analysis for Training Cohort ====================
")
run_full_analysis(df_cells %>% filter(split_73 == "train"), "Train")

cat("
==================== Running Analysis for Validation Cohort ====================
")
run_full_analysis(df_cells %>% filter(split_73 == "val"), "Val")

cat("
[INFO] Pipeline execution completed successfully.
")
EOF
