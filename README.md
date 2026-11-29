# House Price Prediction Using Machine Learning

A beginner-friendly regression project based on the ANVEXA Virtual Internships brief.

## Objective
Predict median house values using property and location-related features. Compare linear models with a tree-ensemble model and report MAE, RMSE and R².

## Dataset
This project uses the **California Housing** dataset provided by scikit-learn. The first run may need an internet connection to download the dataset. The target is expressed in units of **$100,000**.

## Tools
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib and Streamlit.

## Project structure
```text
House_Price_Prediction_ML/
├── src.py
├── app.py
├── requirements.txt
├── README.md
└── outputs/
```

## Setup on Windows (VS Code / PowerShell)
1. Extract the ZIP file.
2. Open the extracted folder in VS Code.
3. Open Terminal.
4. Create a virtual environment:
   ```powershell
   py -m venv venv
   ```
5. Activate it:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, use:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\venv\Scripts\Activate.ps1
   ```
6. Install libraries:
   ```powershell
   python -m pip install -r requirements.txt
   ```
7. Train and evaluate the models:
   ```powershell
   python src.py
   ```
8. Start the prediction web app:
   ```powershell
   streamlit run app.py
   ```

## What the training script does
1. Loads the California Housing data and writes EDA summaries.
2. Creates a target distribution plot and correlation heatmap.
3. Engineers room/household, bedroom/room, population/household and income-room interaction features.
4. Splits data into training and test sets before fitting preprocessing.
5. Uses a pipeline with median imputation and standard scaling.
6. Trains Ridge, Lasso and Gradient Boosting regression models.
7. Tunes Gradient Boosting using RandomizedSearchCV with 5-fold cross-validation.
8. Tests a log-transformed target and compares its RMSE.
9. Reports MAE, RMSE and R² and saves the model with the lowest test RMSE.
10. Calculates permutation feature importance.

## Output files
The `outputs` folder is populated after `python src.py` runs:
- `eda_summary.csv`
- `missing_values.csv`
- `target_distribution.png`
- `correlation_heatmap.png`
- `model_comparison.csv`
- `feature_importance.csv`
- `feature_importance.png`
- `best_model.joblib`
- `model_info.json`

## Important methodology notes
- The test set is kept separate from model fitting and hyperparameter tuning.
- Preprocessing is inside a scikit-learn pipeline, so imputation and scaling are fitted on training folds only.
- Cross-validation is performed on the training set only.
- Do not claim a particular model is best until you run the experiment and inspect `model_comparison.csv`.
- This dataset is California-specific; results may not generalize to other regions or current market prices.
- This project is for learning and demonstration, not a real estate appraisal service.

## Viva preparation
**Why regression?** The output is a continuous numeric value (house value).

**What is MAE?** Average absolute difference between actual and predicted values.

**What is RMSE?** Square root of average squared prediction error; it penalizes large errors more strongly.

**What is R²?** A measure of how much target variation is explained by the model; it can be negative on poor predictions.

**How is data leakage avoided?** Split first; fit preprocessing and tune models using training data only. The test set is used for final evaluation.

**Why feature engineering?** Ratios and interactions can represent useful relationships not explicit in the original columns.

**Why use 5-fold cross-validation?** It evaluates candidate settings over five training folds rather than relying on one validation split.
