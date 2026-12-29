# Used Car Price Prediction using Stacking Regressor

A supervised continuous regression project that predicts the resale valuation (`selling_price`) of used cars in India using a two-level **Stacking Regressor** ensemble combining **Random Forest**, **Gradient Boosting**, and **XGBoost** with a **RidgeCV** meta-regressor.

## 1. Problem Definition
The Indian used car market is fragmented and prices fluctuate non-linearly based on brand equity, age, mileage, engine capacity, and usage history. Sellers and small dealerships lack a standardized, data-driven benchmark. This project builds an automated valuation pipeline to minimize both bias and variance using ensemble stacking.

## 2. Architecture & Concepts Used
- **Level-0 Base Learners:**
  - **Random Forest Regressor (Bagging):** Reduces variance by averaging parallel decision trees.
  - **Gradient Boosting Regressor (Boosting):** Sequentially reduces residual errors.
  - **XGBoost Regressor (Regularized Boosting):** Adds L1/L2 regularization to prevent overfitting.
- **Level-1 Meta-Regressor:**
  - **RidgeCV:** Learns optimal combination weights from 5-fold out-of-fold predictions of the Level-0 models.
- **Preprocessing & Feature Engineering:**
  - Target encoding for high-cardinality `brand` and `model` columns (fit strictly on training data to prevent leakage).
  - One-hot encoding for `seller_type`, `fuel_type`, and `transmission_type`.
  - Feature scaling (`StandardScaler`) for numerical columns (`vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`).
- **Evaluation Metrics:** `R² Score`, `RMSE`, and `MAE`.

## 3. Dataset (`cardekho_imputated.csv`)
- **Rows / Columns:** 15,411 listings × 14 columns (0 missing values).
- **Key Features:** `car_name`, `brand`, `model`, `vehicle_age`, `km_driven`, `seller_type`, `fuel_type`, `transmission_type`, `mileage`, `engine`, `max_power`, `seats`.
- **Target:** `selling_price` (in ₹).

## 4. Model Performance Summary

### Baseline Models (Top 3 Selected)
| Model | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | 0.9863 | **0.9447** | **204,118.57** | 94,806.77 |
| **Gradient Boost Regressor** | 0.9651 | 0.9421 | 208,849.89 | 107,488.19 |
| **XGBoost Regressor** | 0.9907 | 0.9406 | 211,463.49 | **92,359.29** |
| Decision Tree | 0.9995 | 0.9042 | 268,567.83 | 120,576.76 |
| K-Neighbors Regressor | 0.8936 | 0.8910 | 286,470.93 | 110,475.10 |
| Linear / Lasso / Ridge | 0.8369 | 0.7599 | ~425,140 | ~196,756 |

### Final Tuned Stacking Ensemble (`RF + GBM + XGBoost → RidgeCV`)
- **Training R²:** `0.8695` | **Test R²:** `0.8335`
- **Training RMSE:** `₹325,375.53` | **Test RMSE:** `₹354,033.91`
- **Sample Prediction** (Maruti Swift, 5 yrs, 40,000 km, Petrol, Manual): **`₹379,053.09`**

## 5. Tech Stack
- **Language:** Python 3
- **Data Analysis:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`StackingRegressor`, `RandomForestRegressor`, `GradientBoostingRegressor`, `RidgeCV`, `RandomizedSearchCV`, `StandardScaler`), `xgboost` (`XGBRegressor`), `joblib`
- **Environment:** Jupyter Notebook / Google Colab

## 6. How to Run
1. Upload `used_car_price_prediction_stacking_regressor.ipynb` to Google Colab (via **File → Upload notebook**).
2. Upload `cardekho_imputated.csv` to the Colab **Files** sidebar (same working directory).
3. Run all cells (**Runtime → Run all**). For faster execution on free Colab CPUs, reduce `n_iter=20, cv=5` to `n_iter=5, cv=3` in the `RandomizedSearchCV` cell.
4. Saved artifacts (`car_price_model.pkl`, `scaler.pkl`, `brand_mapping.pkl`, `model_mapping.pkl`, `training_columns.pkl`) are generated automatically for reuse in the inference pipeline.
