# Housing Price Prediction with RFE and Backward Elimination (OLS)

An end-to-end Jupyter Notebook pipeline for predicting property prices on `Housing.csv` (545 records, 13 raw columns, zero missing values) using feature encoding, `MinMaxScaler`, Recursive Feature Elimination (RFE), `statsmodels` Ordinary Least Squares (OLS), Variance Inflation Factor (VIF) diagnostics, residual analysis, holdout evaluation, and a schema-safe pricing utility.

## Project Highlights

- **Leak-Safe Data Pipeline:** Binary mapping for `yes`/`no` attributes, one-hot encoding for `furnishingstatus` (with dummy-variable trap awareness), 70/30 train-test split (`381` train, `164` test), and `MinMaxScaler` fitted strictly on the training set.
- **Iterative Feature Selection:** Combines RFE with Backward Elimination and modular VIF/Tolerance checks (`evaluate_vif`) to prune redundant predictors while preserving explanatory power.
- **Diagnostic Rigor:** Pairs OLS summary metrics with training residual distributions, normality checks (Shapiro-Wilk and D'Agostino $K^2$), test-set scatter evaluation, and relative coefficient share charts.
- **Deployment Utility:** Includes `estimate_property_price`, a reusable inference helper aligned to `lm2.params.index` and the fitted scaler schema.

## Final Model Summary (Model 2 — 9 Predictors)

After removing `bedrooms` during Backward Elimination, all remaining 9 predictors satisfy $p < 0.05$ and $\text{VIF} < 5$ (`area`: 4.52, `mainroad`: 4.26, down to `hotwaterheating`: 1.12).

| Metric | Value | Notes |
| :--- | :--- | :--- |
| Training Observations | 381 | 70% split |
| Test Observations | 164 | 30% split |
| $R^2$ (Train) | 0.666 | Explains 66.6% of training price variance |
| Adjusted $R^2$ (Train) | 0.658 | Strong parsimony after dropping `bedrooms` |
| F-statistic | 82.37 | $p = 6.67 \times 10^{-83}$ |
| Durbin-Watson | 2.107 | No significant serial autocorrelation |
| Condition Number | 10.0 | Well-conditioned design matrix |
| Residual Skew / Kurtosis | 1.044 / 6.938 | Positive right tail from high-value listings |

### Final Regression Equation

$$\widehat{\text{Price}} = 2{,}030{,}000 + 2{,}734{,}000\,\text{area} + 2{,}391{,}000\,\text{bathrooms} + 1{,}266{,}000\,\text{stories} + 619{,}600\,\text{mainroad} + 450{,}200\,\text{guestroom} + 1{,}064{,}000\,\text{hotwaterheating} + 820{,}400\,\text{airconditioning} + 772{,}300\,\text{parking} + 753{,}700\,\text{prefarea}$$

## Feature Impact Ranking (Relative Coefficient Share)

| Rank | Feature | Coefficient | Share (%) | Tier |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `area` | `2.734e+06` | 25.15% | Structural Core |
| 2 | `bathrooms` | `2.391e+06` | 22.00% | Structural Core |
| 3 | `stories` | `1.266e+06` | 11.64% | Structural Core |
| 4 | `hotwaterheating` | `1.064e+06` | 9.79% | Utility & Climate |
| 5 | `airconditioning` | `8.204e+05` | 7.55% | Utility & Climate |
| 6 | `parking` | `7.723e+05` | 7.10% | Access, Parking & Space |
| 7 | `prefarea` | `7.537e+05` | 6.93% | Access, Parking & Space |
| 8 | `mainroad` | `6.196e+05` | 5.70% | Access, Parking & Space |
| 9 | `guestroom` | `4.502e+05` | 4.14% | Access, Parking & Space |

## Scenario Simulation Results

Comparing two 4,000-unit-area single-story listings with main-road access and one parking space:

- **Baseline Listing (Profile A):** `3,427,367.63` (1 bathroom, no AC, no preferred area)
- **Upgraded Listing (Profile B):** `6,197,018.65` (2 bathrooms, AC enabled, preferred area enabled)
- **Value Premium Delta:** `+2,769,651.02` (`+80.80%` relative uplift)

## Notebook Structure

1. Data loading, validation, and encoding (`Housing.csv`)
2. Exploratory Data Analysis (distributions, boxplots, correlation matrix)
3. Train-test split and `MinMaxScaler` normalization
4. Feature selection via RFE
5. OLS modeling, VIF/Tolerance diagnostics, and Backward Elimination (Model 2)
6. Residual analysis (bias metrics, histogram/KDE, Shapiro-Wilk & D'Agostino $K^2$ tests)
7. Test-set feature alignment and prediction execution
8. Visual model evaluation (actual vs. predicted scatter plot)
9. Final model equation and coefficient table
10. Model explainability (relative weight table and annotated bar chart)
11. Price calculator utility function (`estimate_property_price`) and scenario simulation

## Tech Stack

- **Python** (`numpy`, `pandas`, `scipy`)
- **Modeling & Diagnostics** (`statsmodels`, `scikit-learn`)
- **Visualization** (`matplotlib`, `seaborn`)

## Setup and Usage

```bash
git clone <repository-url>
cd <repository-folder>
pip install numpy pandas scipy statsmodels scikit-learn matplotlib seaborn jupyter
jupyter notebook
