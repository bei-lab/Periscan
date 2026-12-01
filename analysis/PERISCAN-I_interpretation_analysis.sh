#!/usr/bin/env bash
# ==============================================================================
# PERISCAN-I Model Interpretation & Downstream Statistical Analysis Pipeline
#
# Description:
#   Comprehensive analysis pipeline for PERISCAN-I interpretation across 9
#   target immune cell types:
#     Step 1 (Python): Quantifies effect sizes (Cohen's d) for top features,
#                      identifies cancer-specific signatures, and calculates both
#                      cell-level and sample-level (pseudobulk) signature scores.
#     Step 2 (R):      Performs multivariable linear regression adjusting for
#                      clinical covariates (Age, Sex, BMI, Smoking) using the
#                      limma empirical Bayes framework to compare Cancer vs. HC.
#
# Inputs:
#   - ${DATA_DIR}/pbmc_annotated_dataset.h5ad
#   - ${DATA_DIR}/feature_importance_top100.csv
#   - ${DATA_DIR}/sample_metadata.csv
#
# Outputs:
#   - ${RESULTS_DIR}/d1_mat_cancer_vs_hc.csv
#   - ${RESULTS_DIR}/d2_mat_cancer_vs_ad.csv
#   - ${RESULTS_DIR}/cancer_specific_signatures_d0.1.csv
#   - ${RESULTS_DIR}/shared_cancer_specific_genes_d0.1.csv
#   - ${RESULTS_DIR}/cell_level_signature_scores.csv
#   - ${RESULTS_DIR}/Pseudobulk_score.csv
#   - ${RESULTS_DIR}/Global_Gradient_Limma_stats_AllCombined.csv
# ==============================================================================

set -euo pipefail

# Directory paths configuration (support environment override)
export DATA_DIR="${DATA_DIR:-./data}"
export RESULTS_DIR="${RESULTS_DIR:-./results}"

mkdir -p "${RESULTS_DIR}"

echo "[INFO] ======================================================================"
echo "[INFO] Starting PERISCAN-I Interpretation Pipeline"
echo "[INFO] Data directory:    ${DATA_DIR}"
echo "[INFO] Results directory: ${RESULTS_DIR}"
echo "[INFO] ======================================================================"

# ------------------------------------------------------------------------------
# Step 1: Python - Feature Interpretation and Signature Scoring
# ------------------------------------------------------------------------------
echo "
[INFO] === Step 1: Feature Interpretation and Signature Scoring ==="

python3 - << 'EOF'
import os
import sys
from collections import Counter, defaultdict
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

# Configure paths from environment variables
data_dir = os.environ.get("DATA_DIR", "./data")
results_dir = os.environ.get("RESULTS_DIR", "./results")

h5ad_path = os.path.join(data_dir, "pbmc_annotated_dataset.h5ad")
feature_csv_path = os.path.join(data_dir, "feature_importance_top100.csv")
score_output_path = os.path.join(results_dir, "Pseudobulk_score.csv")

# Verify required files
for p in [h5ad_path, feature_csv_path]:
    if not os.path.exists(p):
        sys.exit(f"[ERROR] Required input file not found: {p}")

target_cell_types = [
    "CD8_TEM-GZMK",
    "NaiveB-TCL1A",
    "CD8_Naive-CCR7",
    "CD56lowCD16high NK-TYROBP",
    "CD56lowCD16high NK-LAG3",
    "CD4_Naive-CCR7",
    "CD14+ Monocyte",
    "CD8_Temra-FGFBP2",
    "CD4_TCM-GPR183",
]

# 1. Load dataset and features
print("[INFO] Loading single-cell dataset and feature importance rankings...")
adata = sc.read_h5ad(h5ad_path)
adata.obs_names_make_unique()
gene_df = pd.read_csv(feature_csv_path)

def assign_group(disease):
    if disease == "HC":
        return "HC"
    if disease == "AD":
        return "AD"
    return "Cancer"

disease_col = "Disease" if "Disease" in adata.obs.columns else "disease"
adata.obs["group_three"] = adata.obs[disease_col].apply(assign_group)

adata_final = adata[adata.obs["my_annotation"].isin(target_cell_types)].copy()

valid_gene_df = gene_df[gene_df["celltype"].isin(target_cell_types)].dropna(subset=["gene"])
all_target_genes = list(
    set(valid_gene_df["gene"].astype(str)).intersection(adata_final.var_names)
)
print(f"[INFO] Valid target genes intersecting dataset: {len(all_target_genes)}")

# 2. Batch effect size (Cohen's d) calculation
print("[INFO] Computing Cohen's d effect sizes (Cancer vs. HC and Cancer vs. AD)...")
X_data = adata_final[:, all_target_genes].X
if hasattr(X_data, "toarray"):
    X_data = X_data.toarray()

expr_df = pd.DataFrame(X_data, index=adata_final.obs_names, columns=all_target_genes)
meta_df = adata_final.obs[["my_annotation", "group_three"]]
combined_df = pd.concat([meta_df, expr_df], axis=1)

agg_df = combined_df.groupby(["my_annotation", "group_three"]).agg(["mean", "var", "count"])

def calc_cohen_d(mu1, var1, n1, mu2, var2, n2, eps=1e-9):
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (mu1 - mu2) / (pooled_std + eps)

results_d1 = {}
results_d2 = {}

for ct in target_cell_types:
    try:
        s_ca = agg_df.loc[(ct, "Cancer")]
        s_hc = agg_df.loc[(ct, "HC")]
        s_ad = agg_df.loc[(ct, "AD")]

        d1 = calc_cohen_d(
            s_ca.xs("mean", level=1),
            s_ca.xs("var", level=1),
            s_ca.xs("count", level=1).iloc[0],
            s_hc.xs("mean", level=1),
            s_hc.xs("var", level=1),
            s_hc.xs("count", level=1).iloc[0],
        )
        d2 = calc_cohen_d(
            s_ca.xs("mean", level=1),
            s_ca.xs("var", level=1),
            s_ca.xs("count", level=1).iloc[0],
            s_ad.xs("mean", level=1),
            s_ad.xs("var", level=1),
            s_ad.xs("count", level=1).iloc[0],
        )
        results_d1[ct] = d1
        results_d2[ct] = d2
    except KeyError:
        continue

d1_mat = pd.DataFrame(results_d1).T
d2_mat = pd.DataFrame(results_d2).T

d1_mat.to_csv(os.path.join(results_dir, "d1_mat_cancer_vs_hc.csv"))
d2_mat.to_csv(os.path.join(results_dir, "d2_mat_cancer_vs_ad.csv"))

# 3. Identify cancer-specific signatures
print("[INFO] Classifying cancer-specific signature genes (threshold = 0.1)...")
threshold = 0.1
records = []

for ct in target_cell_types:
    ct_genes = valid_gene_df[valid_gene_df["celltype"] == ct]["gene"].unique()
    for g in ct_genes:
        if (
            g in d1_mat.columns
            and g in d2_mat.columns
            and ct in d1_mat.index
            and ct in d2_mat.index
        ):
            v1 = d1_mat.loc[ct, g]
            v2 = d2_mat.loc[ct, g]

            if pd.isna(v1) or pd.isna(v2):
                continue

            sig_type = "None"
            if v1 > threshold and v2 > threshold:
                sig_type = "Spec_Up"
            elif v1 < -threshold and v2 < -threshold:
                sig_type = "Spec_Down"
            elif v1 > threshold and v2 < -threshold:
                sig_type = "Gradient"

            if sig_type != "None":
                records.append(
                    {
                        "celltype": ct,
                        "gene": g,
                        "signature_type": sig_type,
                        "d1_cancer_vs_hc": v1,
                        "d2_cancer_vs_ad": v2,
                    }
                )

df_all_sigs = pd.DataFrame(records)
df_all_sigs.to_csv(
    os.path.join(results_dir, "cancer_specific_signatures_d0.1.csv"),
    index=False,
)

# Shared genes summary across cell types
shared_records = []
for sig_type in ["Spec_Up", "Spec_Down", "Gradient"]:
    sub = df_all_sigs[df_all_sigs["signature_type"] == sig_type]
    gene_counts = Counter(sub["gene"])
    for gene, count in gene_counts.items():
        if count > 1:
            cts = sub[sub["gene"] == gene]["celltype"].tolist()
            shared_records.append(
                {
                    "signature_type": sig_type,
                    "gene": gene,
                    "shared_count": count,
                    "cell_types": ";".join(cts),
                }
            )

df_shared = pd.DataFrame(shared_records)
df_shared.to_csv(
    os.path.join(results_dir, "shared_cancer_specific_genes_d0.1.csv"),
    index=False,
)

# 4. Signature scoring (cell-level and pseudobulk sample-level)
print("[INFO] Computing cell-level and pseudobulk sample-level signature scores...")
score_types = ["Spec_Up", "Spec_Down", "Gradient"]
score_dict = defaultdict(lambda: defaultdict(list))
for _, row in df_all_sigs.iterrows():
    score_dict[row["celltype"]][row["signature_type"]].append(row["gene"])

for ct in target_cell_types:
    for stype in score_types:
        genes = score_dict[ct][stype]
        valid_genes = [g for g in genes if g in adata_final.var_names]
        score_name = f"Score_{ct}__{stype}"
        if len(valid_genes) > 0:
            sc.tl.score_genes(
                adata_final,
                gene_list=valid_genes,
                score_name=score_name,
                use_raw=False,
            )
        else:
            adata_final.obs[score_name] = np.nan

global_signatures = {
    f"Global_{stype}": list(
        df_all_sigs[df_all_sigs["signature_type"] == stype]["gene"].unique()
    )
    for stype in score_types
}

for name, genes in global_signatures.items():
    valid_genes = [g for g in genes if g in adata_final.var_names]
    if len(valid_genes) > 0:
        sc.tl.score_genes(
            adata_final,
            gene_list=valid_genes,
            score_name=name,
            use_raw=False,
        )
    else:
        adata_final.obs[name] = np.nan

# Cell-level scores export
score_cols = [c for c in adata_final.obs.columns if "Score_" in c or "Global_" in c]
obs_cols = ["new_sample", "my_annotation", disease_col, "group_three"] + score_cols
adata_final.obs[obs_cols].to_csv(
    os.path.join(results_dir, "cell_level_signature_scores.csv")
)

# Pseudobulk sample-level z-score aggregation
mean_scores = adata_final.obs.groupby(["new_sample", disease_col])[score_cols].mean()
mean_scores = mean_scores.dropna(axis=1, how="all")

def robust_zscore(df):
    std = df.std(ddof=0)
    std[std == 0] = 1.0
    return (df - df.mean()) / std

z_scores = robust_zscore(mean_scores)
z_scores.reset_index().to_csv(score_output_path, index=False)

print(f"[INFO] Step 1 finished. Pseudobulk scores saved to: {score_output_path}")
EOF

# ------------------------------------------------------------------------------
# Step 2: R - Covariate-Adjusted Differential Analysis (limma)
# Note:
#   Multivariable linear regression is performed in R using the limma empirical
#   Bayes framework, adjusting for clinical covariates: Age, Sex, BMI, Smoking.
# ------------------------------------------------------------------------------
echo "
[INFO] === Step 2: R limma Empirical Bayes Regression ==="

Rscript - << 'EOF'
suppressPackageStartupMessages({
  library(dplyr)
  library(limma)
})

# Retrieve paths from environment variables
data_dir <- Sys.getenv("DATA_DIR", "./data")
results_dir <- Sys.getenv("RESULTS_DIR", "./results")

meta_path <- file.path(data_dir, "sample_metadata.csv")
score_path <- file.path(results_dir, "Pseudobulk_score.csv")
output_path <- file.path(results_dir, "Global_Gradient_Limma_stats_AllCombined.csv")

if (!file.exists(meta_path) || !file.exists(score_path)) {
  stop("[ERROR] Required input files missing for Step 2.")
}

print("[INFO] Loading metadata and pseudobulk scores for limma regression...")
meta <- read.csv(meta_path)
score <- read.csv(score_path)

meta_clean <- meta %>%
  select(new_sample, Age, Sex, BMI, Smoking) %>%
  distinct(new_sample, .keep_all = TRUE)

df_all <- score %>%
  left_join(meta_clean, by = "new_sample") %>%
  mutate(Disease = trimws(Disease))

all_cancers <- setdiff(unique(df_all$Disease), c("HC", "AD"))

run_score_limma_single <- function(sub_df, target_cancer, formula_covs = c("Age", "Sex", "BMI", "Smoking")) {
  subset_samples <- sub_df %>% filter(Disease %in% c("HC", target_cancer))
  keep_vars <- c("new_sample", "Disease", "Global_Gradient", formula_covs)
  sample_covs <- subset_samples[, keep_vars] %>% na.omit()

  sample_covs$Disease <- factor(sample_covs$Disease, levels = c("HC", target_cancer))
  n_hc <- sum(sample_covs$Disease == "HC")
  n_cancer <- sum(sample_covs$Disease == target_cancer)

  if (n_hc < 3 || n_cancer < 3) return(NULL)

  formula_str <- paste("~ 0 + Disease", if (length(formula_covs) > 0) paste("+", paste(formula_covs, collapse = " + ")) else "")
  design <- model.matrix(as.formula(formula_str), data = sample_covs)
  colnames(design) <- make.names(colnames(design))

  score_mat <- matrix(sample_covs$Global_Gradient, nrow = 1)
  rownames(score_mat) <- "Global_Gradient"
  colnames(score_mat) <- sample_covs$new_sample

  fit <- lmFit(score_mat, design)
  contrast_str <- paste0("Disease", make.names(target_cancer), " - DiseaseHC")

  contrast_matrix <- tryCatch(
    makeContrasts(contrasts = contrast_str, levels = design),
    error = function(e) NULL
  )
  if (is.null(contrast_matrix)) return(NULL)

  fit_contrast <- contrasts.fit(fit, contrast_matrix)
  fit_bayes <- eBayes(fit_contrast)

  top_res <- topTable(fit_bayes, number = Inf)
  se <- sqrt(fit_bayes$s2.post) * fit_bayes$stdev.unscaled[1, 1]
  df_val <- fit_bayes$df.total[1]
  t_crit <- qt(0.975, df = df_val)
  logFC <- top_res$logFC[1]

  data.frame(
    CancerType = target_cancer,
    logFC      = logFC,
    SE         = se,
    P.Value    = top_res$P.Value[1],
    adj.P.Val  = top_res$adj.P.Val[1],
    CI_lower   = logFC - t_crit * se,
    CI_upper   = logFC + t_crit * se,
    N_HC       = n_hc,
    N_Cancer   = n_cancer,
    stringsAsFactors = FALSE
  )
}

print("[INFO] Fitting multivariable linear models across cancer types...")
results_list <- list()
for (cancer in all_cancers) {
  res <- run_score_limma_single(df_all, target_cancer = cancer)
  if (!is.null(res)) results_list[[cancer]] <- res
}

combined_res <- bind_rows(results_list) %>%
  mutate(
    CancerType = reorder(CancerType, logFC),
    Sig = case_when(
      adj.P.Val < 0.05 ~ "FDR < 0.05",
      P.Value < 0.05   ~ "P < 0.05",
      TRUE             ~ "Not Sig"
    )
  )

write.csv(combined_res, output_path, row.names = FALSE)
cat(sprintf("[INFO] Step 2 finished. Combined limma statistics saved to: %s\n", output_path))
EOF

echo "[INFO] ======================================================================"
echo "[INFO] PERISCAN-I Pipeline executed successfully."
echo "[INFO] ======================================================================"
