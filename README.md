# Bearing Life Prediction in Industrial Machinery

---

## Link to report doc
https://docs.google.com/document/d/19D8eGMA9bSPG9ARcwEG8Q4oaDtF0_zOr2u4RVU2RZFM/edit?usp=sharing

---

## Project Objective
Predicting maintenance requirements for industrial rotating equipment is critical in industry. This project develops a supervised machine learning model to predict the **Remaining Useful Life (RUL)** of industrial machinery bearings based on operational parameters and vibration feature extraction.

Developed for **ENGR 418: Applied Machine Learning for Engineers** at the University of British Columbia (UBC) Okanagan. Presented to Dr. Ling Bai.

---

## Repository Structure
- `data/`: Extracted NASA IMS Test Dataset
- `notebooks/`: Contains a Google Colab notebook for Exploratory Data Analysis (EDA), feature engineering, and model training and evaluation.
- `results/`: Saved plots, capped/uncapped RUL prediction figures, and model performance metrics (RMSE, MAE, $R^2$).
- `ENGR418ClassProjectFinal.ipynb`: Primary final notebook containing the uncapped & 150 h capped RUL modelling, 5-fold cross-validation, countdown interval metrics, and bidirectional cross-bearing transfer tests
- `ENGR418ClassProjectupdate1.ipynb`: Notebook establishing the Bearing 4 (`ch7`, `ch8`) baseline with log-RMS and Kurtosis feature engineering, initial uncapped vs. 150 h capped RUL plots, and baseline model comparisons.
- `ENGR418ClassProjectupdate2.ipynb`: Notebook expanding the pipeline to Bearing 3 (`ch5`, `ch6`), introducing cumulative countdown interval evaluations (`150–0 h`, `120–0 h`, `80–0 h`), and adding cross-bearing generalization experiments.

---

## Methodology & Modeling
1. **Feature Extraction:** Extracted Root Mean Square (RMS) and excess kurtosis from two accelerometers per failed bearing (Channels 5 & 6 for Bearing 3; Channels 7 & 8 for Bearing 4).
2. **Preprocessing:** Applied a natural log transformation to RMS, smoothed features using a 5-snapshot rolling mean, and standardized inputs via `StandardScaler`.
3. **Target Formulation:** Evaluated both uncapped RUL and capped RUL to isolate late-stage degradation.
4. **Models & Validation:** Compared a mean baseline, `LinearRegression()`, and `RandomForestRegressor(n_estimators=200, random_state=42)` using 5-fold shuffled cross-validation and cross-bearing generalization tests (training on Bearing 3, testing on Bearing 4, and vice versa).

---

## Key Results

### 1. Uncapped RUL (5-Fold Cross-Validation across Full Test)
| Model | Bearing 3 RMSE (h) | Bearing 3 $R^2$ | Bearing 4 RMSE (h) | Bearing 4 $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Baseline** | 235.10 | 0.000 | 235.10 | 0.000 |
| **Linear Regression** | 161.99 | 0.525 | 135.29 | 0.669 |
| **Random Forest** | **48.77** | **0.957** | **24.27** | **0.989** |

### 2. Late-Stage Capped RUL ($\le 150\text{ h}$ Window)
- **Random Forest:** Maintained high accuracy near failure with $R^2 \ge 0.944$ across all final-hour windows (150 h, 120 h, and 80 h), achieving an RMSE as low as **3.22 h** (Bearing 3) and **1.85 h** (Bearing 4).
- **Cross-Bearing Generalization:** When tested on an unseen bearing (capped at 150 h), Random Forest achieved $R^2 = 0.721$ ($\text{RMSE} = 20.49\text{ h}$) for $B3 \rightarrow B4$ and $R^2 = 0.499$ ($\text{RMSE} = 27.44\text{ h}$) for $B4 \rightarrow B3$, demonstrating viability as an early-warning indicator rather than a long-range life estimator.

---
## Setup and Usage
```bash
git clone https://github.com/RaidenBrooke/ENGR4182026ProjectGroup5.git
cd ENGR4182026ProjectGroup5
pip install numpy pandas scikit-learn matplotlib jupyter
