#!/usr/bin/env bash
# ==============================================================================
# PERISCAN-II Model Interpretation & Patient Consistency Pipeline
#
# Description:
#   Comprehensive analysis pipeline for PERISCAN-II interpretation across 9
#   target immune cell types:
#     Step 1: One-vs-Rest Specificity Analysis (Cohen's d pooling & exclusivity filtering).
#     Step 2: GO Biological Process (GOBP) Pathway Activity Scoring across stratified subsamples.
#     Step 3: PAAD Patient Consistency & Clinical Stage Statistical Evaluation
#             (Bootstrap Cohen's d, consistency rate, and Fisher's exact stage enrichment test).
#
# Inputs:
#   - ${DATA_DIR}/pbmc_annotated_dataset.h5ad
#   - ${DATA_DIR}/genes_used_with_max_importance.csv
#   - ${DATA_DIR}/go_enrichment_results.csv
#   - ${DATA_DIR}/c5.go.bp.v2023.2.Hs.symbols.gmt
#
# Outputs:
#   - ${RESULTS_DIR}/Cancer_Specific_OneVsRest_Markers_DirectionAware.csv
#   - ${RESULTS_DIR}/pbmc_obs_scored_sampled.csv.gz
#   - ${RESULTS_DIR}/PAAD_Pseudobulk_Patient_Consistency.csv
#   - ${RESULTS_DIR}/PAAD_Stage_Association_Fisher_Stats.csv
# ==============================================================================

set -euo pipefail

# Directory paths
export DATA_DIR="${DATA_DIR:-./data}"
export RESULTS_DIR="${RESULTS_DIR:-./results}"

mkdir -p "${RESULTS_DIR}"

echo "[INFO] ======================================================================"
echo "[INFO] Starting PERISCAN-II Complete Interpretation Pipeline"
echo "[INFO] Data directory:    ${DATA_DIR}"
echo "[INFO] Results directory: ${RESULTS_DIR}"
echo "[INFO] ======================================================================"

python3 - << 'EOF'
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
import scanpy as sc

# Configure paths from environment variables
data_dir = os.environ.get('DATA_DIR', './data')
results_dir = os.environ.get('RESULTS_DIR', './results')

h5ad_path = os.path.join(data_dir, 'pbmc_annotated_dataset.h5ad')
genes_importance_path = os.path.join(data_dir, 'genes_used_with_max_importance.csv')
enrich_csv_path = os.path.join(data_dir, 'go_enrichment_results.csv')
gmt_file_path = os.path.join(data_dir, 'c5.go.bp.v2023.2.Hs.symbols.gmt')

# Verify required files
for p in [h5ad_path, genes_importance_path, enrich_csv_path, gmt_file_path]:
    if not os.path.exists(p):
        sys.exit(f"[ERROR] Required input file not found: {p}")

print("[INFO] Loading single-cell dataset...")
adata = sc.read_h5ad(h5ad_path)

if not adata.obs.index.is_unique:
    print("[WARNING] Non-unique cell identifiers detected. Calling obs_names_make_unique()...")
    adata.obs_names_make_unique()

target_cell_types = [
    'CD8_TEM-GZMK', 'NaiveB-TCL1A', 'CD8_Naive-CCR7',
    'CD56lowCD16high NK-TYROBP', 'CD56lowCD16high NK-LAG3', 'CD4_Naive-CCR7',
    'CD14+ Monocyte', 'CD8_Temra-FGFBP2', 'CD4_TCM-GPR183'
]

def assign_group(d):
    if d == 'HC':
        return 'HC'
    if d == 'AD':
        return 'AD'
    return 'Cancer'

adata.obs['group_three'] = adata.obs['Disease'].apply(assign_group)

# ==============================================================================
# STEP 1: One-vs-Rest Intra-Cancer Differential Effect Size & Exclusivity
# ==============================================================================
print("\n[INFO] === Step 1: One-vs-Rest Specificity Analysis ===")
df_features = pd.read_csv(genes_importance_path)
celltype_gene_dict = df_features.groupby('celltype')['gene'].unique().to_dict()
all_candidate_genes_raw = set(df_features['gene'].unique())
all_candidate_genes = [g for g in all_candidate_genes_raw if g in adata.var_names]
print(f"[INFO] Intersecting candidate genes: {len(all_candidate_genes)}")

# Subset cancer cohort excluding non-target cell types, COAD, and STAD
mask_step1 = (
    (adata.obs['my_annotation'].isin(target_cell_types)) &
    (adata.obs['group_three'] == 'Cancer') &
    (~adata.obs['Disease'].isin(['COAD', 'STAD']))
)
adata_sub = adata[mask_step1][:, all_candidate_genes]
print(f"[INFO] Cancer cells retained for Step 1: {adata_sub.n_obs}")

X_data = adata_sub.X.toarray() if hasattr(adata_sub.X, "toarray") else adata_sub.X
expr_df = pd.DataFrame(X_data, index=adata_sub.obs_names, columns=all_candidate_genes)
meta_df = adata_sub.obs[['my_annotation', 'Disease']]
combined_df = pd.concat([meta_df, expr_df], axis=1)

agg_disease = combined_df.groupby(['my_annotation', 'Disease'])[all_candidate_genes].agg(['mean', 'var', 'count'])

def calc_cohen_d(n1, mu1, var1, n2, mu2, var2, eps=1e-9):
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    return (mu1 - mu2) / (pooled_std + eps)

def combine_rest_stats(stats_df, target_disease):
    rest_stats = stats_df.drop(index=target_disease)
    n_k = rest_stats.xs('count', level=1, axis=1).iloc[:, 0]
    mu_k = rest_stats.xs('mean', level=1, axis=1)
    var_k = rest_stats.xs('var', level=1, axis=1)
    n_total = n_k.sum()
    mu_total = (mu_k.multiply(n_k, axis=0)).sum() / n_total
    ss_within = (var_k.multiply(n_k - 1, axis=0)).sum()
    ss_between = (mu_k.subtract(mu_total, axis=1) ** 2).multiply(n_k, axis=0).sum()
    var_total = (ss_within + ss_between) / (n_total - 1)
    return n_total, mu_total, var_total

intra_results = []
INTRA_THRESHOLD = 0.1

for ct in target_cell_types:
    if ct not in agg_disease.index.get_level_values(0):
        continue
    ct_stats = agg_disease.loc[ct]
    cancers_in_ct = ct_stats.index.unique()
    if len(cancers_in_ct) < 2:
        continue

    for cur_cancer in cancers_in_ct:
        s_test = ct_stats.loc[cur_cancer]
        n_t = s_test.xs('count', level=1).iloc[0]
        mu_t = s_test.xs('mean', level=1)
        var_t = s_test.xs('var', level=1)
        n_r, mu_r, var_r = combine_rest_stats(ct_stats, cur_cancer)
        d_intra = calc_cohen_d(n_t, mu_t, var_t, n_r, mu_r, var_r)

        candidate_list = celltype_gene_dict.get(ct, [])
        for gene in candidate_list:
            if gene in d_intra.index:
                val_intra = d_intra[gene]
                if val_intra > INTRA_THRESHOLD:
                    intra_results.append({
                        "disease": cur_cancer,
                        "cell_type": ct,
                        "gene": gene,
                        "cohen_d_intra": float(val_intra),
                        "marker_type": "Unique_Up"
                    })
                elif val_intra < -INTRA_THRESHOLD:
                    intra_results.append({
                        "disease": cur_cancer,
                        "cell_type": ct,
                        "gene": gene,
                        "cohen_d_intra": float(val_intra),
                        "marker_type": "Unique_Down"
                    })

df_res = pd.DataFrame(intra_results)
step1_out_path = os.path.join(results_dir, "Cancer_Specific_OneVsRest_Markers_DirectionAware.csv")
if not df_res.empty:
    occurrence = df_res.groupby(['cell_type', 'gene', 'marker_type']).size().reset_index(name='occur_count')
    df_final = pd.merge(df_res, occurrence[occurrence['occur_count'] == 1], on=['cell_type', 'gene', 'marker_type'])
    df_final = df_final.drop(columns=['occur_count'])
    df_final.to_csv(step1_out_path, index=False)
    print(f"[INFO] Step 1 finished. Saved {len(df_final)} exclusive markers to {step1_out_path}")
else:
    print("[WARNING] Step 1 yielded no significant markers matching criteria.")

# ==============================================================================
# STEP 2: Pathway Activity Scoring across Stratified Subsamples
# ==============================================================================
print("\n[INFO] === Step 2: GOBP Pathway Activity Scoring ===")
target_pathways_dict = {
    "CD14+ Monocyte": ["GO:0045087", "GO:0006954", "GO:0006909", "GO:0050900", "GO:0007155", "GO:0019882"],
    "CD4_Naive-CCR7": ["GO:0002181", "GO:0042254", "GO:0006412", "GO:0007049", "GO:0072676"],
    "CD4_TCM-GPR183": ["GO:0042110", "GO:0034097", "GO:0019221", "GO:0007155", "GO:0050900"],
    "CD56lowCD16high NK-TYROBP": ["GO:0001906", "GO:0001909", "GO:0042267", "GO:0002443", "GO:0002252"],
    "CD56lowCD16high NK-LAG3": ["GO:0007166", "GO:0050776", "GO:0001817", "GO:0002252", "GO:0006955"],
    "CD8_Naive-CCR7": ["GO:0002181", "GO:0042254", "GO:0006412", "GO:0044237", "GO:0042110"],
    "CD8_TEM-GZMK": ["GO:0034097", "GO:0001816", "GO:0071345", "GO:0042110", "GO:0050900"],
    "CD8_Temra-FGFBP2": ["GO:0001906", "GO:0001909", "GO:0002252", "GO:0034341", "GO:0050900"],
    "NaiveB-TCL1A": ["GO:0050851", "GO:0050853", "GO:0042113", "GO:0002495", "GO:0002181"]
}

def to_gobp(desc):
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(desc).upper()).strip("_")
    return f"GOBP_{s}"

enrich_df = pd.read_csv(enrich_csv_path)
id_to_desc_map = dict(zip(enrich_df["ID"], enrich_df["Description"]))

def read_full_gmt(path):
    gmt_dict = {}
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split("	")
            if len(parts) >= 3:
                gmt_dict[parts[0]] = parts[2:]
    return gmt_dict

all_gmt_db = read_full_gmt(gmt_file_path)

def get_sampled_indices(adata_obj, cell_type_col, disease_col, target_cts, max_per_group=10000):
    obs_df = adata_obj.obs
    exclude_diseases = ["AD", "HC", "COAD", "STAD"]
    is_valid_disease = ~obs_df[disease_col].astype(str).str.upper().isin(exclude_diseases)
    is_target_ct = obs_df[cell_type_col].isin(target_cts)
    valid_obs = obs_df[is_valid_disease & is_target_ct].copy()
    sampled_indices = []
    groups = valid_obs.groupby([disease_col, cell_type_col], observed=True)
    for (dis, ct), group in groups:
        if len(group) > max_per_group:
            sampled_indices.extend(group.sample(max_per_group, random_state=42).index)
        else:
            sampled_indices.extend(group.index)
    return sampled_indices

sampled_idx = get_sampled_indices(
    adata,
    cell_type_col="my_annotation",
    disease_col="Disease",
    target_cts=target_cell_types,
    max_per_group=10000
)
a_sampled = adata[sampled_idx].copy()
print(f"[INFO] Stratified subsampling complete: {a_sampled.n_obs} cells selected.")

for ct, go_list in target_pathways_dict.items():
    success_count = 0
    a_ct = a_sampled[a_sampled.obs["my_annotation"] == ct].copy()
    if a_ct.n_obs == 0:
        continue

    for go_id in go_list:
        if go_id not in id_to_desc_map:
            continue
        desc = id_to_desc_map[go_id]
        gmt_key = to_gobp(desc)
        if gmt_key not in all_gmt_db:
            keywords = [w for w in str(desc).upper().replace("VIA", "").split() if len(w) > 3]
            candidates = [k for k in all_gmt_db.keys() if all(kw in k for kw in keywords[:2])]
            if candidates:
                gmt_key = candidates[0]
            else:
                continue

        genes = all_gmt_db[gmt_key]
        valid_genes = [g for g in genes if g in a_ct.var_names]
        if len(valid_genes) >= 3:
            score_col_name = f"Score_{ct}__{gmt_key}"
            try:
                sc.tl.score_genes(a_ct, gene_list=valid_genes, score_name=score_col_name, use_raw=False)
                adata.obs.loc[a_ct.obs.index, score_col_name] = a_ct.obs[score_col_name]
                success_count += 1
            except Exception as e:
                print(f"[ERROR] Scoring failed for '{go_id}': {e}")
    print(f"[INFO] [{ct}] Scored {success_count} / {len(go_list)} pathways.")

step2_out_path = os.path.join(results_dir, "pbmc_obs_scored_sampled.csv.gz")
score_cols = [c for c in adata.obs.columns if c.startswith("Score_")]
sampled_obs = adata.obs.dropna(subset=score_cols, how="all")
sampled_obs.to_csv(step2_out_path, compression="gzip")
print(f"[INFO] Step 2 finished. Saved scored obs ({sampled_obs.shape[0]} cells) to {step2_out_path}")

# ==============================================================================
# STEP 3: PAAD Patient Consistency & Clinical Stage Statistical Analysis
# ==============================================================================
print("\n[INFO] === Step 3: PAAD Patient Consistency & Clinical Stage Evaluation ===")
paad_gene_map = {
    "CD14+ Monocyte": ["STAT1", "SAMHD1", "LYST", "DOCK8", "ARHGAP25"],
    "CD56lowCD16high NK-TYROBP": ["IFITM1", "IFITM2", "NKG7", "TYROBP", "FCER1G", "FASLG", "TBX21"],
    "CD56lowCD16high NK-LAG3": ["IFITM1", "IFITM2", "GBP1", "PSMB9", "FASLG"],
    "CD8_Temra-FGFBP2": ["KLRG1", "STAT1", "IFITM2", "GBP1", "GBP5", "PSMB9"],
    "NaiveB-TCL1A": ["HLA-DRB1", "HLA-DPA1", "IGHM", "CCR7", "IFITM2"]
}

ordered_cell_types = [
    "CD8_Temra-FGFBP2",
    "CD56lowCD16high NK-LAG3",
    "CD56lowCD16high NK-TYROBP",
    "NaiveB-TCL1A",
    "CD14+ Monocyte"
]
stage_cols = ['Stage I', 'Stage II', 'Stage III', 'Stage IV']
min_cells_threshold = 10

target_genes = list(set([g for genes in paad_gene_map.values() for g in genes if g in adata_sub.var_names]))

mask_step3 = adata_sub.obs['my_annotation'].isin(ordered_cell_types)
adata_target = adata_sub[mask_step3][:, target_genes]

pb_df = pd.DataFrame(
    adata_target.X.toarray() if hasattr(adata_target.X, 'toarray') else adata_target.X,
    index=adata_target.obs_names,
    columns=adata_target.var_names
)
pb_df['new_sample'] = adata_target.obs['new_sample'].values
pb_df['my_annotation'] = adata_target.obs['my_annotation'].values

cell_counts = pb_df.groupby(['my_annotation', 'new_sample']).size().reset_index(name='n_cells')
valid_samples = cell_counts[cell_counts['n_cells'] >= min_cells_threshold]

patient_pb = pb_df.groupby(['my_annotation', 'new_sample'])[target_genes].mean().reset_index()
patient_pb = pd.merge(patient_pb, valid_samples, on=['my_annotation', 'new_sample'], how='inner')

sample_meta = adata_target.obs[['new_sample', 'Disease', 'Stage']].drop_duplicates().set_index('new_sample')
patient_pb['Disease'] = patient_pb['new_sample'].map(sample_meta['Disease'])
patient_pb['Stage'] = patient_pb['new_sample'].map(sample_meta['Stage'])

def clean_stage(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper().replace(" ", "")
    if s.startswith("STAGE"):
        s = s[5:]
    return {"I": "Stage I", "II": "Stage II", "III": "Stage III", "IV": "Stage IV"}.get(s, np.nan)

patient_pb['Stage_Clean'] = patient_pb['Stage'].apply(clean_stage)

def compute_sample_cohen_d(paad_vals, non_paad_vals):
    n1, n2 = len(paad_vals), len(non_paad_vals)
    if n1 < 2 or n2 < 2:
        return np.nan
    m1, m2 = np.mean(paad_vals), np.mean(non_paad_vals)
    v1, v2 = np.var(paad_vals, ddof=1), np.var(non_paad_vals, ddof=1)
    denom = (n1 - 1) * v1 + (n2 - 1) * v2
    if denom <= 0:
        return np.nan
    s_pooled = np.sqrt(denom / (n1 + n2 - 2))
    if s_pooled == 0 or not np.isfinite(s_pooled):
        return np.nan
    return (m1 - m2) / s_pooled

np.random.seed(42)
n_boot = 1000
patient_consistency_results = []
stage_table_data = []

for ct in ordered_cell_types:
    genes = paad_gene_map[ct]
    ct_pb = patient_pb[patient_pb['my_annotation'] == ct]
    paad_df = ct_pb[ct_pb['Disease'] == 'PAAD']
    non_paad_df = ct_pb[ct_pb['Disease'] != 'PAAD']
    n_paad = len(paad_df)
    n_rest = len(non_paad_df)

    for gene in genes:
        if gene not in ct_pb.columns:
            continue
        paad_vals = paad_df[gene].values
        non_paad_vals = non_paad_df[gene].values
        if len(paad_vals) < 2 or len(non_paad_vals) < 2:
            continue
        d_obs = compute_sample_cohen_d(paad_vals, non_paad_vals)
        if not np.isfinite(d_obs):
            continue

        boot_ds = []
        for _ in range(n_boot):
            paad_boot = np.random.choice(paad_vals, size=n_paad, replace=True)
            non_paad_boot = np.random.choice(non_paad_vals, size=n_rest, replace=True)
            d_b = compute_sample_cohen_d(paad_boot, non_paad_boot)
            boot_ds.append(d_b)
        boot_ds = np.array(boot_ds)
        if np.all(np.isnan(boot_ds)):
            continue

        ci_lower = float(np.nanpercentile(boot_ds, 2.5))
        ci_upper = float(np.nanpercentile(boot_ds, 97.5))
        non_paad_median = np.median(non_paad_vals)
        k_count = int(np.sum(paad_vals > non_paad_median))
        consistency_rate = float(k_count / n_paad)

        patient_consistency_results.append({
            'cell_type': ct,
            'gene': gene,
            'cohen_d': float(d_obs),
            'ci_lower_95': ci_lower,
            'ci_upper_95': ci_upper,
            'consistency_rate': consistency_rate,
            'n_consistent': k_count,
            'n_paad': n_paad,
            'n_rest': n_rest
        })

        paad_df_gene = paad_df.copy()
        paad_df_gene['Consistent'] = paad_df_gene[gene] > non_paad_median
        for group_label, is_consistent in [('Inconsistent', False), ('Consistent', True)]:
            grp_df = paad_df_gene[(paad_df_gene['Consistent'] == is_consistent) & (paad_df_gene['Stage_Clean'].notna())]
            counts = {sc: 0 for sc in stage_cols}
            if len(grp_df) > 0:
                for st_val in grp_df['Stage_Clean']:
                    if st_val in counts:
                        counts[st_val] += 1
            stage_table_data.append({
                'cell_type': ct,
                'gene': gene,
                'consistency_group': group_label,
                'n_total': len(grp_df),
                **counts
            })

df_consistency = pd.DataFrame(patient_consistency_results)
df_stage_counts = pd.DataFrame(stage_table_data)

# Fisher's exact test for Early (Stage I/II) vs Late (Stage III/IV) Stage enrichment
stage_fisher_records = []
for (ct, gene), grp in df_stage_counts.groupby(['cell_type', 'gene']):
    incons = grp[grp['consistency_group'] == 'Inconsistent'].iloc[0]
    cons = grp[grp['consistency_group'] == 'Consistent'].iloc[0]
    e_incons = incons['Stage I'] + incons['Stage II']
    l_incons = incons['Stage III'] + incons['Stage IV']
    e_cons = cons['Stage I'] + cons['Stage II']
    l_cons = cons['Stage III'] + cons['Stage IV']

    if (e_incons + l_incons > 0) and (e_cons + l_cons > 0):
        odds_ratio, p_val = fisher_exact([[e_incons, l_incons], [e_cons, l_cons]])
    else:
        odds_ratio, p_val = np.nan, np.nan

    stage_fisher_records.append({
        'cell_type': ct,
        'gene': gene,
        'early_stage_inconsistent': int(e_incons),
        'late_stage_inconsistent': int(l_incons),
        'early_stage_consistent': int(e_cons),
        'late_stage_consistent': int(l_cons),
        'odds_ratio': float(odds_ratio) if np.isfinite(odds_ratio) else np.nan,
        'p_value': float(p_val) if np.isfinite(p_val) else np.nan
    })

df_fisher = pd.DataFrame(stage_fisher_records)
valid_p = df_fisher['p_value'].notna()
df_fisher['fdr_bh'] = np.nan
if valid_p.any():
    _, df_fisher.loc[valid_p, 'fdr_bh'], _, _ = multipletests(df_fisher.loc[valid_p, 'p_value'], method='fdr_bh')

# Export Step 3 statistical tables
step3_consistency_out = os.path.join(results_dir, "PAAD_Pseudobulk_Patient_Consistency.csv")
step3_stage_out = os.path.join(results_dir, "PAAD_Stage_Association_Fisher_Stats.csv")

df_consistency.to_csv(step3_consistency_out, index=False)
df_fisher.to_csv(step3_stage_out, index=False)

print(f"[INFO] Step 3 finished.")
print(f"[INFO] Patient consistency stats saved to: {step3_consistency_out}")
print(f"[INFO] Stage association Fisher stats saved to: {step3_stage_out}")
EOF

echo "[INFO] ======================================================================"
echo "[INFO] PERISCAN-II Pipeline executed successfully."
echo "[INFO] ======================================================================"
