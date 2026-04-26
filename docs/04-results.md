# 04 — Results & Evaluation

All metrics on this page are produced by [`notebook/CustNetGC_Research.ipynb`](../notebook/CustNetGC_Research.ipynb). Re-running the notebook regenerates all figures and numbers.

## Headline Metrics

The notebook reports per-class and aggregate metrics on a held-out test split. Open the notebook's evaluation cells (search for `accuracy_score`, `f1_score`, `roc_auc_score`) for the exact values from the latest run.

## Confusion Matrix

![Confusion matrix](../figures/Picture16.png)
*Confusion matrix on the held-out test set.*

## ROC & AUC

![ROC curves](../figures/Picture17.png)
*ROC curves per class with AUC values.*

## Precision-Recall

![Precision-Threshold](../figures/Picture20.png)
*Precision vs threshold curves per class.*

## F1, Sensitivity, Specificity

![F1 / Sensitivity / Specificity](../figures/Picture22.png)
*Per-class breakdown of F1, sensitivity, and specificity.*

## Comparative Analysis

The CustNetGC ensemble was compared against three baselines: SAE, RBF-SVM, and CNN-TL.

![Comparative bar chart](../figures/Picture30.png)
*Comparative analysis vs SAE / RBF-SVM / CNN-TL (adapted from reference paper).*

## CatBoost Feature Importance

The top GAP-layer features identified by CatBoost are visualized below — these correspond to the most discriminative regions in the spectral-slope representation.

![CatBoost feature importance](../figures/Picture25.png)

---

For the full evaluation methodology — including k-fold setup, false-accept-rate curves, and per-fold variance — see the corresponding cells in the research notebook.
