# Heart Disease Risk Clustering

Unsupervised segmentation of 50,000 patients into **Low / Medium / High** cardiac risk tiers using KMeans, with no predefined risk weights and a leakage-free evaluation.

**Stack:** Python, pandas, NumPy, scikit-learn, SciPy, SHAP, Matplotlib, Seaborn

---

## Motivation

Risk scores for heart disease are usually built from weights that someone chose in advance (for example, "blood pressure counts twice as much as BMI"). This project asks a different question: **if we give a clustering algorithm every clinical and lifestyle field with equal standing, what risk groups does the data form on its own, and which fields actually drive them?**

Two principles shaped the design:

1. **No assumed weights.** KMeans sees all 23 encoded features unweighted. Feature importance is measured *after* clustering (ANOVA and SHAP), never assumed before it.
2. **No leakage, and honest validation.** The train/test split happens before any fitting, the label `Heart_Disease` is never used to form clusters, and the results are checked with several independent methods, including their weaknesses.

---

## Dataset

- **File:** `synthetic_heart_disease_dataset.csv` (a synthetic dataset from Kaggle, `synthetic-heart-disease-dataset`)
- **Size:** 50,000 rows, 21 columns, no missing values after cleaning, no duplicates removed
- **Target-like column:** `Heart_Disease` (0/1), about 46% positive. It is used **only** to name the clusters and to validate them, never to build them.

| Group | Fields |
|---|---|
| Continuous (7) | Age, BMI, Systolic_BP, Diastolic_BP, Heart_Rate, Blood_Sugar_Fasting, Cholesterol_Total |
| Binary (5) | Hypertension, Diabetes, Hyperlipidemia, Family_History, Previous_Heart_Attack |
| Lifestyle categories | Smoking, Alcohol_Intake, Physical_Activity, Diet, Stress_Level |
| Not used for clustering | Gender, Weight, Height (BMI already captures weight and height) |

> The data is synthetic, so findings describe this dataset and **must not be read as clinical evidence**.

---

## Pipeline

| Step | What it does |
|---|---|
| 1. Load and clean | Read the CSV; treat the literal `"None"` in `Alcohol_Intake` as a category rather than a missing value; drop duplicates. |
| 2. Diagnostic re-check | For fields with surprisingly low correlation to `Heart_Disease` (blood pressure, blood sugar, heart rate, smoking, alcohol, stress): Welch t-tests, Cohen's d, decile breakdowns, chi-square, Cramer's V. This is **diagnostic only**; every field still enters the clustering. |
| 3. Encode | Continuous fields are z-scored. Binary flags stay 0/1. Ordered lifestyle categories are one-hot encoded with the healthiest level dropped as the baseline. This gives **23 columns**, all with equal standing. |
| 4. Split | Stratified **70/30 train/test split before any fitting** (35,000 train / 15,000 test). The scaler and KMeans are fit on train only. |
| 5. Cluster | KMeans with K = 3 (`random_state=42`, `n_init=10`) on the 23 encoded features. Test rows are only assigned with `predict`. |
| 6. Name the tiers | Cluster IDs are arbitrary, so they are ordered by mean `Heart_Disease` rate on train and named Low, Medium, High. This labeling plays no part in forming the clusters. |
| 7. Learn the weights | One-way ANOVA F-statistic per feature across the three clusters, giving a **data-derived** importance for every criterion. |
| 8. Validate structure | Elbow method (K = 2 to 7) and silhouette score on train and test. |
| 9. Stability check | A leave-one-group-out style check using the three `Physical_Activity` levels as pseudo-groups (the dataset has no natural group column). |
| 10. Interpret with SHAP | KMeans has no feature importance, so a Random Forest proxy (200 trees, depth 9) is trained to predict cluster membership on train, then explained with SHAP on 800 test rows. |

---

## Results

### Tier sizes (all 50,000 patients)

| Tier | Patients | Share |
|---|---|---|
| Low | 15,647 | 31.3% |
| Medium | 18,731 | 37.5% |
| High | 15,622 | 31.2% |

### Heart disease rate by tier

| Tier | Train | Test |
|---|---|---|
| Low | 25.2% | 26.3% |
| Medium | 45.9% | 45.1% |
| High | 67.8% | 68.5% |

The ordering is built in on train (tiers are named by it), so the **test column is the real check**: the pattern holds on 15,000 unseen patients.

### What drives the clusters

| Rank | Feature | ANOVA F | Mean abs. SHAP |
|---|---|---|---|
| 1 | Systolic_BP | 34,914.9 | 0.2208 |
| 2 | Age | 20,694.1 | 0.1648 |
| 3 | BMI | 12.9 | 0.0045 |
| 4 | Blood_Sugar_Fasting | 11.4 | 0.0040 |
| 5 | Diastolic_BP | 9.4 | 0.0037 |

ANOVA and SHAP agree on the **same top 5 features in the same order**. The segmentation is driven almost entirely by **systolic blood pressure and age**; the other 21 criteria contribute orders of magnitude less, which is why the weight plots use a log scale.

### Validation

| Check | Result |
|---|---|
| Silhouette (train / test) | 0.061 / 0.062 |
| Elbow inertia, K = 2 to 7 | 321,326 / 305,275 / 292,492 / 282,711 / 274,310 / 266,980 |
| SHAP proxy classifier accuracy (test) | 0.952 (macro F1 0.95) |

### Figures (saved by the notebook)

| | |
|---|---|
| ![Correlation heatmap](correlation_heatmap.png) | ![Tier balance](tier_balance_pie.png) |
| ![PCA view](cluster_pca_view.png) | ![Learned weights](learned_weights.png) |
| ![Elbow and silhouette](elbow_and_silhouette.png) | ![LOGO stability](logo_stability_check.png) |
| ![SHAP importance](shap_feature_importance.png) | |

---

## Limitations (read before reusing the results)

- **The cluster structure is weak.** A silhouette of about 0.06 means the three groups overlap heavily, and the elbow curve falls smoothly with no clear bend at K = 3. K = 3 was chosen for interpretability (Low / Medium / High), not because the data strongly supports three clusters.
- **Two features dominate.** Systolic_BP and Age account for nearly all the separation, so this is close to a two-variable segmentation.
- **The 0.952 proxy accuracy is not clinical validity.** It only shows the cluster labels are predictable from the same inputs that created them.
- **The stability check is mixed.** Held-out `Moderate` activity reproduces the expected ordering (24.4% / 46.8% / 68.0%). Held-out `Active` gives a weak gradient (44.1% / 45.7% / 49.5%), and held-out `Sedentary` is not monotonic (Medium 57.3% vs High 56.2%).
- **Individual fields show almost no link to the outcome.** Blood pressure, blood sugar, heart rate, smoking, alcohol and stress have near-zero effect sizes against `Heart_Disease` (|Cohen's d| < 0.015, Cramer's V < 0.006), a typical sign of synthetic data.
- **Synthetic data only.** Nothing here has been tested on real patients.

---

## Repository contents

```
.
├── kmeans_heart_risk_tiers.ipynb        # full pipeline (Kaggle-ready)
├── synthetic_heart_disease_dataset.csv  # input data
├── *.png                                # figures written by the notebook
└── README.md
```

## How to run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy shap
jupyter notebook kmeans_heart_risk_tiers.ipynb
```

The notebook was written for Kaggle. To run it locally, change `DATA_PATH` in the **Load & Clean Data** cell to the CSV's local path:

```python
DATA_PATH = "synthetic_heart_disease_dataset.csv"
```

The random seed is fixed (`RANDOM_STATE = 42`), so tier sizes and rates should reproduce.

## Possible next steps

- Compare KMeans with Gaussian mixtures or hierarchical clustering, and test other values of K.
- Re-run on a real clinical dataset and check whether blood pressure and age still dominate.
- Replace the proxy-classifier accuracy with a stability measure such as adjusted Rand index across resampled fits.
- Add a real group column (such as site or visit) for a true leave-one-group-out check.

## Author

Samia Tabassum Chowdhury
