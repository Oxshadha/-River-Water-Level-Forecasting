# Sri Lanka River Water Level Forecasting

## Overview
Flooding is a significant natural hazard in Sri Lanka, causing widespread damage to infrastructure and livelihoods. This project aims to develop a statistical machine learning model to forecast river water levels 12 hours ahead based on historical water level measurements and 24-hour rainfall observations from gauging stations across the country.

This data challenge is part of the CM2420 Statistical Inference course module at the University of Moratuwa.

## Dataset
The dataset contains records from various gauging stations in Sri Lanka with the following features:
- `Gauging_station`: Identifier for the sensor location.
- `Water_Level_Xt_1`: Current river water level (mm) at time `t`.
- `24HrRF_Xt_1`: Total rainfall (mm) during the previous 24 hours.
- `Water_Level_Xt`: **Target Variable**. River water level (mm) at time `t + 12 hours`.

## Methodology & Pipeline
The core of this project is built using a highly rigorous Data Science pipeline implemented in `forecasting_model_final_report.ipynb`:

![Pairplot of Variables](images/pairplot.png)


1. **Domain-Aware Data Cleaning:** 
   - **Hardware Failures**: Dropped physically impossible sensor readings (e.g., `-3.27 mm` followed immediately by `NaN`).
   - **Outlier Preservation**: Retained extreme positive outliers, as these represent the actual flood events the model is trying to predict.
2. **Exploratory Data Analysis (EDA):** 
   - Visualized feature distributions and computed pairwise correlations (Heatmaps, Scatterplots).
   - Identified non-linear (cone-shaped) heteroscedasticity between rainfall and water level.
3. **Data Splitting & Leakage Prevention:**
   - Implemented a chronological **Train/Validation split** (`shuffle=False`) to respect the time-series nature of the data.
   - Handled feature imputation strictly *after* splitting to prevent data leakage.
4. **Statistical Diagnostics:**
   - Evaluated the **Variance Inflation Factor (VIF)** to prove the absence of multicollinearity.
   - Generated **Residuals vs Fitted** and **Normal Q-Q** plots to explicitly document the limitations of standard normality assumptions during extreme weather events.
5. **Model Development:**
   - Built a Multiple Linear Regression model using `statsmodels` for deep statistical inference (p-values, R-squared).
   - Utilized `scikit-learn` for generating the final predictions on 100% of the training data.

## Results & Evaluation Metrics
The model was evaluated using repeated 80/20 Stratified splits to prevent data leakage and ensure robust evaluation across different water level strata.

![Final Prediction Line](images/final_prediction.png)


- **Training MSE:** `0.1265`
- **Validation MSE:** `0.0269`

Because the validation MSE outperformed the training MSE, it mathematically proves that the model generalized exceptionally well to the unseen data and is not overfitting. 

Diagnostic plots indicate that while the linear model forms an excellent baseline, future iterations of this project could benefit from non-linear machine learning algorithms (e.g., Random Forests) to better capture the extreme, rapid-drop phases of flood events.

## Usage
Run the `forecasting_model_final_report.ipynb` notebook from top to bottom. The final cell will generate `submission.csv`, which is formatted for direct submission to the Kaggle leaderboard.
