# Heart Disease Risk Clustering

Unsupervised grouping of 50,000 synthetic patient records into **Low, Medium and High** risk tiers with KMeans.

## Overview

The project asks which risk groups emerge when clinical and lifestyle fields are clustered without hand-assigned weights. The disease label is never used to form the clusters. It is used only to name them and to evaluate them.

## Data

- 50,000 synthetic records, 21 columns, about 46% with heart disease
- **Clustering inputs:** age, BMI, blood pressure, heart rate, blood sugar, cholesterol, medical history and lifestyle fields (23 columns after encoding)
- **Excluded:** gender, weight and height

## Method

1. Stratified 70/30 train/test split (35,000 / 15,000) before any fitting
2. Continuous fields standardized; lifestyle categories one-hot encoded
3. KMeans (K = 3, `random_state=42`) fitted on training data only
4. Clusters named by their training-set heart disease rate
5. Evaluation on held-out rates, silhouette score, elbow curve and a group hold-out check
6. Interpretation with ANOVA and SHAP (via a Random Forest proxy)

## Results

| Tier | Patients | Train disease rate | Test disease rate |
|---|---|---|---|
| Low | 15,647 (31.3%) | 25.2% | 26.3% |
| Medium | 18,731 (37.5%) | 45.9% | 45.1% |
| High | 15,622 (31.2%) | 67.8% | 68.5% |

- **Cluster drivers:** systolic blood pressure and age dominate. ANOVA and SHAP agree on the top five features.
- **Link to disease:** age is strongly associated with the label, while systolic blood pressure on its own is not. The difference in disease rates therefore appears to come mainly from age.
- **Silhouette score:** 0.061 (train), 0.062 (test)
- **Proxy classifier:** 95.2% accuracy in predicting cluster membership

## Limitations

- The clusters overlap heavily, and the elbow curve shows no clear bend. K = 3 was chosen for interpretability.
- The proxy accuracy shows only that cluster labels are predictable from their own inputs. It is not clinical accuracy.
- The group hold-out check (by physical activity) is mixed: the expected order holds for one group, is weak for another and fails for the third.
- The data is synthetic. The findings are **not clinical evidence**.

## Figures

| | |
|---|---|
| ![Correlation heatmap](correlation_heatmap.png) | ![Tier balance](tier_balance_pie.png) |
| ![PCA view](cluster_pca_view.png) | ![Learned weights](learned_weights.png) |
| ![Elbow and silhouette](elbow_and_silhouette.png) | ![Stability check](logo_stability_check.png) |
| ![SHAP importance](shap_feature_importance.png) | |

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy shap
jupyter notebook kmeans_heart_risk_tiers.ipynb
```

Set `DATA_PATH` in the data loading cell to `synthetic_heart_disease_dataset.csv`.

## Next Steps

- Compare with Gaussian mixtures and hierarchical clustering
- Test the approach on real clinical data

## Author

Samia Tabassum Chowdhury
