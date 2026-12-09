---
title: A personalized federated deep learning framework predicts student
  performance in large-scale examinations across heterogeneous regional
  distributions
related: []
collections:
  - TMRWX
citekey: gokcePersonalizedFederatedDeep2026
zotero-key: P3SNMU5M
---
# A personalized federated deep learning framework predicts student performance in large-scale examinations across heterogeneous regional distributions

[Zotero](zotero://select/library/items/P3SNMU5M) [Gokce et al. - 2026 - A personalized federated deep learning framework predicts student performance in large-scale examina.pdf](file:///Users/khoivo/Library/CloudStorage/GoogleDrive-huykhoi123hv@gmail.com/My%20Drive/Zotero/Gokce%20et%20al.%20-%202026%20-%20A%20personalized%20federated%20deep%20learning%20framework%20predicts%20student%20performance%20in%20large-scale%20examina.pdf)

## Summary

Gokce, Cukurova & Esmeli (2026), *Scientific Reports* 16:36370. DOI: 10.1038/s41598-026-70854-2

### Question
Can a personalized federated learning (PFL) framework match centralized models at predicting national exam performance, without pooling raw regional records, while handling non-IID regional data and giving regional explanations? Gap claimed: prior educational FL work uses small, single-institution data and treats FL as an accuracy-for-privacy trade-off (p.4).

### Data and method
- **Data:** 1,094,954 anonymized records from Türkiye's Ministry of National Education, high school entrance exam, 2019–2024 (p.5).
- **Predictors:** 31 features in six domains: academic performance (e.g. MSGG), attendance and mobility, instructional factors (e.g. classroom density CDIX), student traits, family background, school context (p.6–8).
- **Target:** General Success Score Percentile (GSSP), 0.01–100, lower is better (p.6).
- **Clients:** 7 geographic regions (96k–305k students each), stratified 80/10/10 split per region (p.9–10).
- **Non-IID check:** Wasserstein distance (target skew) and Jensen-Shannon divergence (covariate shift). Target skew is highest in East Anatolia (4.12) and Southeast Anatolia (3.89) (Table 2, p.10).
- **Models:** MLP (128-64-32), self-attention model, Deep & Cross Network (DCN) (p.9).
- **Training:** FedProx (μ = 0.01) with sample-size-weighted aggregation, 5 global rounds × 1 local epoch, then each region fine-tunes the global model for 5 epochs (p.10).
- **Evaluation:** 5 seeds, R²/MSE/MAE, paired t-tests across regions; baselines are centralized MLP, attention, XGBoost and Random Forest (p.11–13).
- **Interpretability:** Regional SHAP (GradientExplainer) on each personalized model (p.10–11).

### Main results
| Model | R² |
|---|---|
| Personalized-Fed MLP | **0.7972** |
| Centralized XGBoost | 0.7947 |
| Centralized MLP | 0.7910 |
| Global-Fed MLP | 0.7894 |
| Personalized-Fed Attention | 0.7889 |
| Personalized-Fed DCN | 0.7302 (global-fed 0.6946) |
| Centralized Random Forest | 0.7742 |

(Table 3, p.12; XGBoost and RF on p.13)

- Advantage over centralized XGBoost is small: +0.0025 R², about 1.2% lower MSE and 0.7% lower MAE. It is statistically significant but not substantively large. The authors frame the contribution as competitive accuracy plus decentralization and regional adaptation (p.12–13).
- More complex architectures (attention, DCN) did not beat the MLP. DCN gained most from personalization (+0.036 R²) but stayed behind (p.13).
- By region: highest R² in Aegean and Marmara, higher MSE in the East and Southeast (Table 4, p.12).
- Sensitivity: μ = 0.01 was best. 10 personalization epochs gave MLP 0.7994, a small gain, so 5 epochs was kept (p.13–14).
- SHAP: MSGG dominates in all regions (mean |SHAP| 0.598–0.746), education year is second. Father's education, gender and classroom density matter more in some regions, especially the East and Southeast (Table 7, p.15–16).

### Limitations
- Simulated federation: all 7 clients on one workstation, data from a single national authority. Network latency, bandwidth and independent custodians were not modelled, so results are not evidence of real deployment performance (p.17–18).
- Marginal accuracy gain over XGBoost (p.17).
- SHAP is post-hoc and descriptive, not causal, and may not generalize across cohorts (p.4, p.18).
- Data not public (KVKK, Turkish data-protection law), which limits replication (p.18).
- Reader's caveats (not from the paper): the t-test has only 7 regional observations, only 5 federated rounds were run, and there is no formal privacy analysis such as differential privacy.

## Annotations

```zotquery
views:
  - type: annotations
    name: Annotations
    from: annotations
    filters: item == this.item
    cardWidth: 800
    sort:
      - property: attachment.dateAdded
        direction: ASC
      - property: sortIndex
        direction: ASC
```
