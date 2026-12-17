# Explainable Face Clustering (XAI)

An end-to-end **Explainable AI** pipeline for unsupervised face clustering on the
**Labeled Faces in the Wild (LFW)** dataset. Faces are represented with classical
texture descriptors, balanced with SMOTE, grouped with several clustering
algorithms, and the resulting clusters are explained with a surrogate model
(**SHAP** and **LIME**).

## Overview

Face clustering is inherently hard to interpret: a clustering model only returns
group IDs, with no insight into *why* two faces were placed together. This project
solves that by treating the clustering result as a pseudo-labelled classification
problem and training an interpretable surrogate on top of it.

### Pipeline

1. **Data loading & filtering** – LFW identities with at least 10 images are kept
   (158 people, 4,324 images). Class distribution and imbalance are visualised.
2. **Preprocessing** – images converted to 512×512 grayscale and normalised.
3. **Feature extraction** – **LBP** (Local Binary Patterns) + **HOG**
   (Histogram of Oriented Gradients) descriptors are concatenated per image.
4. **Dimensionality reduction** – `StandardScaler` + **Incremental PCA**.
5. **Class balancing** – **SMOTE** oversampling equalises every identity to 530
   samples (4,324 → 83,740 balanced samples).
6. **Clustering** – four algorithms are compared:
   - **K-Means** (elbow method + silhouette analysis to choose *K*)
   - **DBSCAN**
   - **Agglomerative (Ward) Clustering**
   - **Self-Organizing Map (SOM / MiniSom)** with U-matrix visualisation
7. **Cluster evaluation** – Silhouette Score, Davies–Bouldin Index,
   Calinski–Harabasz Index, intra-class cohesion vs. inter-class separation, and
   2D projections of the clusters.
8. **Explainability (XAI)**
   - **Surrogate Random Forest** trained to mimic the best clustering
     (K-Means) – **95% accuracy** reproducing cluster assignments.
   - **SHAP** – global and cluster-level feature importance explanations.
   - **LIME** – local visual explanations highlighting which image regions
     drive a face's cluster assignment.

## Results

| Metric | Value |
|---|---|
| Identities retained | 158 |
| Original images | 4,324 |
| Balanced samples after SMOTE | 83,740 |
| Best Silhouette Score | 0.0472 (at K = 2) |
| Surrogate Random Forest accuracy | 0.95 |

## Repository structure

```
explainable-face-clustering/
└── explainable_face_clustering.ipynb   # full pipeline: EDA → clustering → XAI
```

## Getting started

1. Download the **LFW Deep-Funneled** dataset (e.g. from Kaggle) and extract it
   locally.
2. Update `data_path` in the *Data Loading and Class Filtering* cell to point to
   your local dataset folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook top to bottom (Jupyter Notebook / JupyterLab / VS Code).

> The notebook contains saved outputs (plots, tables and metrics) so you can
> read the full analysis without re-running it.

## Tech stack

Python · NumPy · pandas · OpenCV · scikit-image (LBP/HOG) · scikit-learn ·
imbalanced-learn (SMOTE) · MiniSom · SHAP · LIME · Matplotlib · Seaborn

## Author

**M. Waqar Azeem** — [@waqarazeem17](https://github.com/waqarazeem17)
