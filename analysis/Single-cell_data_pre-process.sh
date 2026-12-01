#!/usr/bin/env bash
# ==============================================================================
# PERISCAN Single-Cell Data Preprocessing & Multi-Sample Integration Pipeline
#
# Description:
#   This shell script implements the standardized, end-to-end single-cell RNA-seq
#   preprocessing and integration pipeline used in the PERISCAN study:
#     Stage 1: Alignment and transcript counting (10x Genomics Cell Ranger count).
#     Stage 2: Single-cell quality control, ambient RNA removal, and doublet
#              filtering in R (Seurat, SoupX, DoubletFinder).
#     Stage 3: Multi-sample batch effect integration, dimension reduction, and
#              graph-based clustering in Python (Scanpy, Harmony, Leiden).
#
# Standardized Environment Variables & Paths:
#   - DATA_DIR        : Input data directory (default: ./data).
#   - RESULTS_DIR     : Directory where processed objects are stored (default: ./results).
#   - SAMPLE_ID       : Target sample identifier to process (default: sample_id).
#   - FASTQ_DIR       : Demultiplexed FASTQs directory (default: ./fastqs).
#   - REF_DIR         : GRCh38 Cell Ranger reference path (default: ./reference_data/refdata-cellranger-GRCh38).
#   - CELLRANGER_BIN  : Path to cellranger binary (default: cellranger).
#
# Expected Input Files:
#   - Stage 1: FASTQ files under ${FASTQ_DIR}
#   - Stage 2: 10x matrix under ${DATA_DIR}/${SAMPLE_ID} or RDS file under ${DATA_DIR}
#   - Stage 3: ${DATA_DIR}/pbmc_qc_filtered_cells.h5ad (merged singlets from all samples)
#
# Output Files (in RESULTS_DIR):
#   - ${SAMPLE_ID}_filtered_singlets.rds : Decontaminated Seurat object containing high-confidence singlets.
#   - pbmc_integrated_harmony.h5ad       : Integrated AnnData object with Harmony embeddings and Leiden clusters.
# ==============================================================================

set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
RESULTS_DIR="${RESULTS_DIR:-./results}"
SAMPLE_ID="${SAMPLE_ID:-sample_id}"
FASTQ_DIR="${FASTQ_DIR:-./fastqs}"
REF_DIR="${REF_DIR:-./reference_data/refdata-cellranger-GRCh38}"
CELLRANGER_BIN="${CELLRANGER_BIN:-cellranger}"

mkdir -p "${RESULTS_DIR}"

echo "[INFO] ====================================================================="
echo "[INFO] Starting PERISCAN Single-Cell Preprocessing Pipeline"
echo "[INFO] SAMPLE_ID   : ${SAMPLE_ID}"
echo "[INFO] DATA_DIR    : ${DATA_DIR}"
echo "[INFO] RESULTS_DIR : ${RESULTS_DIR}"
echo "[INFO] ====================================================================="

# ==============================================================================
# Stage 1: Alignment & Transcript Quantification (Cell Ranger)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STAGE 1] 10x Genomics Cell Ranger Mapping"
echo "================================================================================"

if command -v "${CELLRANGER_BIN}" >/dev/null 2>&1; then
  echo "[INFO] Executing Cell Ranger count for sample: ${SAMPLE_ID}"
  "${CELLRANGER_BIN}" count     --id="${SAMPLE_ID}"     --transcriptome="${REF_DIR}"     --fastqs="${FASTQ_DIR}"     --sample="${SAMPLE_ID}"     --localcores=16     --nosecondary
  echo "[INFO] Cell Ranger count completed successfully."
else
  echo "[WARN] Cell Ranger executable (${CELLRANGER_BIN}) not found in PATH."
  echo "[WARN] Skipping Stage 1 alignment. Expecting pre-quantified matrix in DATA_DIR for Stage 2."
fi

# ==============================================================================
# Stage 2: QC, SoupX Decontamination & DoubletFinder (R)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STAGE 2] Quality Control, Ambient RNA Removal, and Doublet Filtering (R)"
echo "================================================================================"

Rscript - "${DATA_DIR}" "${RESULTS_DIR}" "${SAMPLE_ID}" << 'EOF'
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]
results_dir <- args[2]
sample_id <- args[3]

suppressPackageStartupMessages({
  library(Seurat)
  library(DoubletFinder)
  library(SoupX)
  library(dplyr)
})

cat(paste0("[INFO] Preprocessing sample: ", sample_id, "
"))

# 1. Locate and read 10x expression matrix or RDS
sample_dir <- file.path(data_dir, sample_id)
outs_matrix <- file.path(sample_dir, "outs", "filtered_feature_bc_matrix")
direct_matrix <- file.path(data_dir, "filtered_feature_bc_matrix")
rds_file <- file.path(data_dir, paste0(sample_id, ".rds"))

if (dir.exists(outs_matrix)) {
  cat(paste0("[INFO] Loading 10x filtered feature matrix from: ", outs_matrix, "
"))
  raw_data <- Read10X(data.dir = outs_matrix)
  TenXdat <- CreateSeuratObject(counts = raw_data, project = sample_id, min.cells = 3, min.features = 200)
} else if (dir.exists(direct_matrix)) {
  cat(paste0("[INFO] Loading 10x filtered feature matrix from: ", direct_matrix, "
"))
  raw_data <- Read10X(data.dir = direct_matrix)
  TenXdat <- CreateSeuratObject(counts = raw_data, project = sample_id, min.cells = 3, min.features = 200)
} else if (file.exists(rds_file)) {
  cat(paste0("[INFO] Loading Seurat RDS object from: ", rds_file, "
"))
  TenXdat <- readRDS(rds_file)
} else {
  stop(paste("[ERROR] Could not find 10x matrix directory or RDS file for sample:", sample_id))
}

# 2. Quality Control (QC) Filtering
mito_features <- grep(pattern = "^MT-", x = rownames(TenXdat), value = TRUE)
TenXdat[["percent.mt"]] <- PercentageFeatureSet(TenXdat, pattern = "^MT-")

cat(paste0("[INFO] Total cells prior to QC: ", ncol(TenXdat), "
"))
TenXdat <- subset(x = TenXdat, subset = nFeature_RNA > 750 & percent.mt < 5 & nCount_RNA > 1000)
cat(paste0("[INFO] Cells retained after QC: ", ncol(TenXdat), "
"))

if (ncol(TenXdat) < 50) {
  stop("[ERROR] Insufficient cells remaining after QC filtering (< 50 cells).")
}

# Initial clustering for SoupX cluster profile
dim_use <- 30
res_use <- 1

TenXdat <- NormalizeData(object = TenXdat, normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
TenXdat <- FindVariableFeatures(object = TenXdat, nfeatures = 2000, verbose = FALSE)
TenXdat <- ScaleData(object = TenXdat, features = VariableFeatures(object = TenXdat), vars.to.regress = c("nCount_RNA", "percent.mt"), verbose = FALSE)
TenXdat <- RunPCA(object = TenXdat, features = VariableFeatures(object = TenXdat), verbose = FALSE)

subset_cells <- TenXdat
subset_cells <- FindNeighbors(object = subset_cells, dims = 1:dim_use, verbose = FALSE)
subset_cells <- FindClusters(object = subset_cells, resolution = res_use, verbose = FALSE)
subset_cells <- RunUMAP(object = subset_cells, dims = 1:dim_use, umap.method = "uwot", verbose = FALSE)

# 3. Ambient RNA Contamination Removal using SoupX
cat("[INFO] Running SoupX ambient RNA estimation and decontamination...
")
counts_mat <- GetAssayData(subset_cells, assay = "RNA", slot = "counts")
sc <- SoupChannel(counts_mat, counts_mat, calcSoupProfile = FALSE)

toc <- sc$toc
soupProf <- data.frame(
  row.names = rownames(toc),
  est       = rowSums(as.data.frame(toc)) / sum(toc),
  counts    = rowSums(as.data.frame(toc))
)

sc <- setSoupProfile(sc, soupProf)
sc <- setClusters(sc, as.numeric(as.character(subset_cells$seurat_clusters)))
sc <- autoEstCont(sc, forceAccept = TRUE)
out <- adjustCounts(sc)

# Update Seurat RNA assay with decontamination-adjusted counts
subset_cells@assays$RNA@counts <- round(out)

# 4. Doublet Detection and Removal using DoubletFinder
cat("[INFO] Preprocessing decontaminated counts for DoubletFinder...
")
subset_cells <- subset(subset_cells, subset = nFeature_RNA >= 750 & percent.mt <= 5 & nCount_RNA >= 1000)
subset_cells <- NormalizeData(object = subset_cells, normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
subset_cells <- FindVariableFeatures(object = subset_cells, nfeatures = 2000, verbose = FALSE)
subset_cells <- ScaleData(object = subset_cells, features = VariableFeatures(object = subset_cells), vars.to.regress = c("nCount_RNA", "percent.mt"), verbose = FALSE)
subset_cells <- RunPCA(object = subset_cells, features = VariableFeatures(object = subset_cells), verbose = FALSE)
subset_cells <- FindNeighbors(object = subset_cells, dims = 1:dim_use, verbose = FALSE)
subset_cells <- FindClusters(object = subset_cells, resolution = res_use, verbose = FALSE)
subset_cells <- RunUMAP(object = subset_cells, dims = 1:dim_use, umap.method = "uwot", verbose = FALSE)

cat("[INFO] Parameter sweep for optimal pK selection...
")
sweep_res_list <- paramSweep_v3(subset_cells, PCs = 1:dim_use)
sweep_stats <- summarizeSweep(sweep_res_list, GT = FALSE)
bcmvn <- find.pK(sweep_stats)
pK <- bcmvn[which.max(bcmvn$BCmetric), "pK"] %>% as.character() %>% as.numeric()
cat(paste0("[INFO] Optimal pK identified: ", pK, "
"))

homotypic_prop <- modelHomotypic(subset_cells@active.ident)
nExp_poi <- round(0.07 * ncol(subset_cells))
nExp_poi_adj <- round(nExp_poi * (1 - homotypic_prop))

# Identify doublets (two-round classification)
cat("[INFO] Classifying doublets with DoubletFinder...
")
subset_cells <- doubletFinder_v3(
  subset_cells,
  PCs = 1:dim_use,
  pN = 0.25,
  pK = pK,
  nExp = nExp_poi,
  reuse.pANN = FALSE
)

pann_col <- grep("pANN", names(subset_cells@meta.data), value = TRUE)
subset_cells <- doubletFinder_v3(
  subset_cells,
  PCs = 1:dim_use,
  pN = 0.25,
  pK = pK,
  nExp = nExp_poi_adj,
  reuse.pANN = pann_col
)

df_cols <- grep("^DF\.classifications", names(subset_cells@meta.data), value = TRUE)
high_of_low <- (subset_cells@meta.data[, df_cols] == "Singlet") + 0

subset_cells@meta.data[high_of_low[, 1] + high_of_low[, 2] == 2, "DF_hi.lo"] <- "Singlet"
subset_cells@meta.data[high_of_low[, 1] + high_of_low[, 2] == 1, "DF_hi.lo"] <- "Doublet_lo"
subset_cells@meta.data[high_of_low[, 1] + high_of_low[, 2] == 0, "DF_hi.lo"] <- "Doublet_hi"

# Filter to retain only Singlets
singlet_cells <- subset_cells[, rownames(subset_cells@meta.data[grepl(subset_cells$DF_hi.lo, pattern = "Singlet"), ])]
cat(paste0("[INFO] Retained singlets: ", ncol(singlet_cells), " / ", ncol(subset_cells), "
"))

out_rds <- file.path(results_dir, paste0(sample_id, "_filtered_singlets.rds"))
saveRDS(singlet_cells, file = out_rds)
cat(paste0("[INFO] Saved filtered singlets Seurat object to: ", out_rds, "
"))
EOF

# ==============================================================================
# Stage 3: Multi-Sample Batch Correction & Harmony Integration (Python)
# ==============================================================================
echo ""
echo "================================================================================"
echo "[STAGE 3] Multi-Sample Batch Correction with Harmony & Leiden Clustering"
echo "================================================================================"

python3 - "${DATA_DIR}" "${RESULTS_DIR}" << 'EOF'
import sys
import os
import scanpy as sc
import scanpy.external as sce

data_dir = sys.argv[1]
results_dir = sys.argv[2]

h5ad_file = os.path.join(data_dir, "pbmc_qc_filtered_cells.h5ad")
if not os.path.exists(h5ad_file):
    alt_file = os.path.join(results_dir, "pbmc_qc_filtered_cells.h5ad")
    if os.path.exists(alt_file):
        h5ad_file = alt_file
    else:
        print(f"[WARN] Merged single-cell AnnData not found at {h5ad_file}.")
        print("[WARN] Skipping Stage 3 integration demonstration.")
        sys.exit(0)

print(f"[INFO] Reading AnnData object: {h5ad_file}")
cell = sc.read_h5ad(h5ad_file)
print(f"[INFO] Initial cell count: {cell.shape[0]}, gene count: {cell.shape[1]}")

# Preserve raw expression counts
cell.raw = cell

# 1. Feature selection: Top 3,000 highly variable genes
print("[INFO] Selecting top 3,000 highly variable genes...")
sc.pp.highly_variable_genes(cell, n_top_genes=3000, subset=True)

# 2. Confounder regression and scaling
print("[INFO] Regressing out technical confounders (total_counts, pct_counts_mt)...")
sc.pp.regress_out(cell, ['total_counts', 'pct_counts_mt'])

print("[INFO] Scaling expression matrix (max_value=10)...")
sc.pp.scale(cell, zero_center=True, max_value=10)

# 3. PCA computation
print("[INFO] Computing PCA with 30 components...")
sc.pp.pca(cell, n_comps=30, svd_solver='randomized')

# 4. Batch correction with Harmony
print("[INFO] Performing Harmony integration across samples (key='sample_id')...")
sce.pp.harmony_integrate(cell, key='sample_id')

# 5. Graph construction, UMAP embedding, and Leiden clustering
print("[INFO] Computing neighborhood graph from Harmony embeddings...")
sc.pp.neighbors(cell, use_rep='X_pca_harmony')

print("[INFO] Computing UMAP manifold coordinates...")
sc.tl.umap(cell)

print("[INFO] Running Leiden community detection (resolution=2.0, flavor='igraph')...")
sc.tl.leiden(cell, resolution=2.0, flavor="igraph")

output_h5ad = os.path.join(results_dir, "pbmc_integrated_harmony.h5ad")
cell.write_h5ad(output_h5ad, compression="gzip")
print(f"[INFO] Successfully saved integrated AnnData object to: {output_h5ad}")
EOF

echo ""
echo "[INFO] PERISCAN single-cell preprocessing pipeline completed successfully."
