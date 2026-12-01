#!/usr/bin/env bash
# ==============================================================================
# PERISCAN Table 1 / Table 2 Reproduction
#
# Description:
#   Rebuilds the published test-set performance tables from the prediction files.
#     Table 1 (PERISCAN-I):  predicted class from the frozen decision rule; class
#                            rows one-vs-rest; overall sensitivity = accuracy;
#                            overall specificity and AUC = mean over Cancer and
#                            Healthy Control.
#     Table 2 (PERISCAN-II): samples called Unknown excluded; class rows
#                            one-vs-rest; overall specificity from pooled
#                            one-vs-rest counts; overall AUC micro-averaged;
#                            top-k = true class among the k most probable classes.
#   Sensitivity and specificity CIs: Wilson. AUC CIs (and the Table 1 overall
#   specificity CI): 1,000 percentile bootstrap replicates stratified by true class.
#
# Inputs:
#   - ${DATA_DIR}/PERISCAN-I_test_predictions.csv
#   - ${DATA_DIR}/PERISCAN-II_test_predictions.csv
#
# Outputs:
#   - ${RESULTS_DIR}/Table1.xlsx
#   - ${RESULTS_DIR}/Table2.xlsx
#
# Usage:
#   bash reproduce_tables.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR="${DATA_DIR:-${SCRIPT_DIR}/predictions}"
export RESULTS_DIR="${RESULTS_DIR:-${SCRIPT_DIR}/table_output}"
export N_BOOTSTRAP="${N_BOOTSTRAP:-1000}"
export BOOTSTRAP_SEED="${BOOTSTRAP_SEED:-0}"
PYTHON="${PYTHON:-python3}"

mkdir -p "${RESULTS_DIR}"

echo "[INFO] Data directory:    ${DATA_DIR}"
echo "[INFO] Results directory: ${RESULTS_DIR}"

"${PYTHON}" - << 'EOF'
import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from sklearn.metrics import roc_auc_score

data_dir = os.environ["DATA_DIR"]
results_dir = os.environ["RESULTS_DIR"]
replicates = int(os.environ["N_BOOTSTRAP"])
rng = np.random.default_rng(int(os.environ["BOOTSTRAP_SEED"]))

Z = 1.959963984540054
DASH = "–"
P1_CANCERS = ["BLCA", "CESC", "COAD", "ESCA", "HNSC", "LIHC", "LUCA", "NPC", "PAAD", "STAD"]
P2_CLASSES = ["BLCA", "CESC", "ESCA", "HNSC", "LIHC", "LUCA", "NPC", "PAAD"]


def wilson(k, n):
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def boot(labels, stat):
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    values = [stat(np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])) for _ in range(replicates)]
    return np.percentile(values, [2.5, 97.5])


def pct(v, lo, hi, sep=""):
    return f"{v:.2f}{sep}[{lo:.2f}{DASH}{hi:.2f}]"


def aucf(v, lo, hi, sep=""):
    return f"{v:.3f}{sep}[{lo:.3f}{DASH}{hi:.3f}]"


def table1(d):
    y, pred = d.true_label.to_numpy(), d.predicted_label.to_numpy()
    present = ["CANCER", "HC"]
    auc = lambda ix, c: roc_auc_score(y[ix] == c, d[f"prob_{c}"].to_numpy()[ix])
    spec = lambda ix, c: np.mean(pred[ix][y[ix] != c] != c)
    everyone = np.arange(len(d))
    rows = []
    for c, name in [("CANCER", "Cancer"), ("AD", "Autoimmune Disease"), ("HC", "Healthy Control")]:
        pos, neg = y == c, y != c
        sens = pct(*wilson(int((pred[pos] == c).sum()), int(pos.sum()))) if pos.any() else DASH
        sp = pct(*wilson(int((pred[neg] != c).sum()), int(neg.sum())))
        a = aucf(auc(everyone, c), *boot(y, lambda ix: auc(ix, c))) if c in present else DASH
        rows.append([name, int(pos.sum()), sens, sp, a])
        if c == "CANCER":
            for t in P1_CANCERS:
                m = d.original_label.to_numpy() == t
                rows.append([t, int(m.sum()), pct(*wilson(int((pred[m] == "CANCER").sum()), int(m.sum()))), DASH, DASH])
    m_spec = lambda ix: np.mean([spec(ix, c) for c in present])
    m_auc = lambda ix: np.mean([auc(ix, c) for c in present])
    lo, hi = boot(y, m_spec)
    rows.append(["Overall", len(d), pct(*wilson(int((pred == y).sum()), len(d))),
                 pct(100 * m_spec(everyone), 100 * lo, 100 * hi), aucf(m_auc(everyone), *boot(y, m_auc))])
    return pd.DataFrame(rows, columns=["Class", "Sample size", "Sensitivity\n(%[95% CI])",
                                       "Specificity\n(%[95% CI])", "AUC [95% CI]"])


def table2(d):
    if "is_unknown" in d.columns:
        d = d[~d.is_unknown.astype(str).str.upper().eq("TRUE")]
    p = d[[f"p_{c}" for c in P2_CLASSES]].to_numpy(np.float64)
    y = np.asarray([P2_CLASSES.index(t) for t in d.original_label])
    pred, rank = p.argmax(1), np.argsort(-p, axis=1)
    rows = []
    for i, c in enumerate(P2_CLASSES):
        pos, neg = y == i, y != i
        lo, hi = boot(y, lambda ix: roc_auc_score(y[ix] == i, p[ix, i]))
        rows.append([c, int(pos.sum()), pct(*wilson(int((pred[pos] == i).sum()), int(pos.sum())), " "),
                     pct(*wilson(int((pred[neg] != i).sum()), int(neg.sum())), " "),
                     aucf(roc_auc_score(pos, p[:, i]), lo, hi, " "),
                     round(100 * np.any(rank[pos, :2] == i, axis=1).mean(), 2),
                     round(100 * np.any(rank[pos, :3] == i, axis=1).mean(), 2)])
    n, k = len(y), int((pred == y).sum())
    onehot = np.eye(len(P2_CLASSES))[y]
    micro = lambda ix: roc_auc_score(onehot[ix].ravel(), p[ix].ravel())
    lo, hi = boot(y, micro)
    neg_total = (len(P2_CLASSES) - 1) * n
    rows.append(["Overall", n, pct(*wilson(k, n), " "), pct(*wilson(neg_total - (n - k), neg_total), " "),
                 aucf(micro(np.arange(n)), lo, hi, " "),
                 round(100 * np.any(rank[:, :2] == y[:, None], axis=1).mean(), 2),
                 round(100 * np.any(rank[:, :3] == y[:, None], axis=1).mean(), 2)])
    return pd.DataFrame(rows, columns=["Cancer", "Sample\nsize", "Sensitivity\n(%[95% CI])",
                                       "Specificity\n(%[95% CI])", "AUC [95% CI]", "Top-2", "Top-3"])


def write_xlsx(table, title, path):
    wb = Workbook()
    ws = wb.active
    ws.append([title])
    ws["A1"].font = Font(name="Arial", bold=True, size=12)
    ws.append(list(table.columns))
    for cell in ws[2]:
        cell.font = Font(name="Arial", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in table.itertuples(index=False):
        ws.append(list(row))
    ws.append([f"Bootstrap CIs: {replicates} stratified percentile replicates, seed {os.environ['BOOTSTRAP_SEED']}."])
    for col, width in zip("ABCDEFG", (22, 12, 24, 24, 22, 10, 10)):
        ws.column_dimensions[col].width = width
    wb.save(path)


t1 = table1(pd.read_csv(os.path.join(data_dir, "PERISCAN-I_test_predictions.csv"), dtype={"sid": str}))
t2 = table2(pd.read_csv(os.path.join(data_dir, "PERISCAN-II_test_predictions.csv"), dtype={"sid": str}))
write_xlsx(t1, "Table 1. PERISCAN-I performance: Disease status classification module (Test set)",
           os.path.join(results_dir, "Table1.xlsx"))
write_xlsx(t2, "Table 2. PERISCAN-II performance: Cancer origin classification module (Test set)",
           os.path.join(results_dir, "Table2.xlsx"))
print(f"[INFO] Wrote {os.path.join(results_dir, 'Table1.xlsx')} and {os.path.join(results_dir, 'Table2.xlsx')}")
EOF
