# Heart Disease Prediction with XGBoost & Optuna

A machine learning project for **binary classification of heart disease** using XGBoost, with automated hyperparameter tuning via Optuna and model interpretability through SHAP.

## Overview

This repository contains a Jupyter notebook that:

- Trains an **XGBoost** classifier on heart disease data
- Uses **Optuna** to search over train/test split ratios (70%–81%) and XGBoost hyperparameters
- Applies **Stratified K-Fold** cross-validation for robust evaluation
- Tunes the classification **threshold** for optimal F1/accuracy
- Provides **SHAP**-based feature importance and explainability
- Includes **Optuna** visualizations (optimization history, parameter importance, slice plots)

## Requirements

- Python 3.8+
- See [requirements.txt](requirements.txt) for package versions.

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/heart-disease-prediction.git
   cd heart-disease-prediction
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Data**
   - The dataset `processed_heart_full_int.csv` is included in the repository. The notebook loads it from the project root by default.

5. **Run the notebook**
   ```bash
   jupyter notebook heartDisaseXGBoost.ipynb
   ```
   Or open it in JupyterLab / VS Code.

## Project Structure

```
heartdis/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── processed_heart_full_int.csv  # Heart disease dataset
└── heartDisaseXGBoost.ipynb      # Main analysis notebook
```

## Data

- **Target:** Binary `target` (e.g. presence/absence of heart disease).
- **Features:** All other columns in the CSV are used as predictors (ensure no IDs or leaky variables).
- The notebook expects a single CSV; column names and preprocessing can be adjusted in the notebook.

## Methodology

| Step | Description |
|------|-------------|
| **Split search** | Optuna tests train sizes from 70% to 81% to find a favorable train/test split. |
| **Hyperparameter tuning** | For each split ratio, Optuna optimizes `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `lambda`, `alpha` (200 trials per ratio). |
| **Final model** | Best ratio and best params are used to train the final XGBoost model. |
| **Threshold tuning** | Classification threshold is optimized (e.g. for F1 or accuracy) on the test set. |
| **Explainability** | SHAP and Optuna plots are used to interpret the model and the search. |

## Results

After running the notebook you will get:

- Best train/test split ratio and best Optuna hyperparameters
- Cross-validation and test metrics (e.g. accuracy, ROC-AUC, F1, confusion matrix)
- SHAP summary and feature importance
- Optuna optimization history and parameter importance plots

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome. Please open an issue or submit a pull request.
