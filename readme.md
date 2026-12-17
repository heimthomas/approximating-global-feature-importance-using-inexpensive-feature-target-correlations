# Approximating Global Feature Importance Using Inexpensive Feature-Target Correlations

This project explores whether inexpensive feature-target correlations can serve as a fast proxy for global feature importance (specifically, mean absolute SHAP values) across synthetic binary classification datasets with different underlying structures.

## Overview

Computing SHAP values for deep neural networks using `shap.DeepExplainer` can be computationally expensive (~4–5 seconds per dataset in this experiment). This notebook benchmarks standard Pearson correlations, target-encoded Pearson correlations, penalized correlations for collinear features, and adjusted interaction correlations against `DeepExplainer` SHAP values on four synthetic datasets, each containing `5,000` samples and `100` features.

## Datasets

Four synthetic binary classification datasets (`N_SAMPLES = 5000`, `N_FEATURES = 100`, `SEED = 42`) are generated using logistic (sigmoid) probabilities and binomial sampling:

1. **Linear (`df_linear`)**: Features are independent standard normal noise. Logits are a linear combination of all features with alternating signs and cycling magnitudes, with no correlations or interactions.
2. **Non-Linear (`df_nonlinear`)**: Features are independent standard normal noise. The first half (`50`) of the features are informative, contributing through non-linear transformations ($x^2$, $\sin(2x)$, $|x|$) as well as linear terms.
3. **Interaction (`df_interaction`)**: Features are independent standard normal noise. Logits are formed purely from pairwise feature products ($x_a \cdot x_b$) with exponentially decaying weights.
4. **Correlated (`df_correlated`)**: Introduces realistic feature-feature correlation using latent factors—a cluster of 5 features ($r \approx 0.85$), a cluster of 3 features ($r \approx 0.70$), and pairs of correlated features ($r \in [0.60, 0.85]$)—before applying linear weights and Gaussian noise.

## Visualization Helpers

* **`plot_log_odds`**: Bins a continuous feature into quantiles (`n_bins=10`), computes the probability of `target=1` per bin (clipped to `[0.001, 0.999]`), and plots the bin mean against the log-odds. Used to generate `linear.pdf` and `nonlinear.pdf`.
* **`plot_interaction`**: Generates a 2D scatter plot of two features, optionally colored by the binary target class. Used to generate `interaction.pdf` and `correlated.pdf`.

## Model Architecture & Training

Each dataset is split into an 80/20 stratified train/test split (`4,000` train, `1,000` test). A 3-layer PyTorch MLP (`SimpleNN`) is trained on each dataset with the following configuration:

* **Architecture**: Three hidden layers (`hidden_dim=512`), each with `BatchNorm1d`, `ReLU`, and `Dropout(0.2)`, followed by a linear output layer.
* **Optimization**: `BCEWithLogitsLoss`, `AdamW` (`lr=0.002`, `weight_decay=1e-4`), `CosineAnnealingLR` scheduler, `batch_size=64`, trained for `200` epochs.

### Model Performance

| Dataset | Train Accuracy | Test Accuracy |
| :--- | :---: | :---: |
| **Linear** | `1.0000` | `0.9010` |
| **Nonlinear** | `1.0000` | `0.6410` |
| **Interaction** | `1.0000` | `0.7030` |
| **Correlated** | `1.0000` | `0.8680` |

## Feature Importance & Approximation Methods

1. **Ground Truth Baseline (`shap.DeepExplainer`)**: Uses `100` training samples as the background set and computes SHAP values on `200` test samples. Global importance is aggregated as the mean absolute SHAP value per feature.
2. **Standard Pearson Correlation**: Computes the direct Pearson correlation between each continuous feature and the binary target.
3. **Target-Encoded Pearson Correlation**: Discretizes continuous features into `10` quantile bins (falling back to uniform binning if needed), applies scikit-learn's `TargetEncoder(smooth='auto', cv=5, random_state=42)`, and computes the Pearson correlation of the encoded features with the target.
4. **Optimized Penalized Correlation (Correlated Dataset)**: Counts how many features have a pairwise absolute correlation $\ge 0.70$ with each feature and penalizes the original target correlation by dividing by $\text{count}^{0.40}$.
5. **Adjusted Interaction Correlation (Interaction Dataset)**: Computes pairwise composite product features ($x_i \cdot x_j$) and adjusts each feature's individual correlation using the strongest interaction pair it participates in:
   $$r_{\text{adj}} = |r_i| + \frac{\max_{\text{pair}}(|r_{i,j}|) - \max(|r_i|, |r_j|)}{2}$$

### Runtime Comparison

| Dataset | `DeepExplainer` SHAP | Standard Pearson | Target Encoding (`TargetEncoder`) | Target-Encoded Pearson | Penalized Correlation | Adjusted Interaction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear** | `4.0315 s` | `0.0512 s` | `0.4373 s` | `0.0816 s` | — | — |
| **Nonlinear** | `5.0441 s` | `0.0475 s` | `0.4333 s` | `0.0677 s` | — | — |
| **Interaction** | `4.4117 s` | `0.0484 s` | `0.3926 s` | `0.0652 s` | — | `3.4293 s` |
| **Correlated** | `4.2369 s` | `0.0552 s` | `0.4715 s` | `0.0625 s` | `0.5264 s` | — |

## Generated Figures

The final section exports clean, minimal PDF plots comparing mean absolute SHAP values (Reference) against each approximation method:
* `linear.pdf`, `nonlinear.pdf`, `interaction.pdf`, `correlated.pdf` (exploratory plots)
* `linear_original_corr.pdf`
* `nonlinear_original_corr.pdf`, `nonlinear_encoded_corr.pdf`
* `correlated_original_corr.pdf`, `correlated_penalized_corr.pdf`
* `interaction_original_corr.pdf`, `interaction_adjusted_corr.pdf`

## Dependencies

* `numpy`
* `pandas`
* `matplotlib`
* `torch`
* `scikit-learn` (requires `TargetEncoder` from `sklearn.preprocessing`)
* `shap`

## Usage

Run the notebook cells sequentially to generate the datasets, save the exploratory PDF plots, train the PyTorch models, compute SHAP values, evaluate all correlation-based approximations, and export the final comparison figures.