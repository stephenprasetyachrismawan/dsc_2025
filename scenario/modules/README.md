# Parkinson's Disease Classification Modules

Modular Python library untuk comprehensive Parkinson's Disease classification experiments.

## 📁 Structure

```
modules/
├── __init__.py           # Package initialization
├── utils.py              # Utility functions
├── preprocessing.py      # Data preprocessing & feature selection
├── sampling.py           # Imbalance handling methods
├── models.py             # Model definitions
├── evaluation.py         # Evaluation metrics & functions
└── visualization.py      # Plotting functions
```

## 📚 Module Descriptions

### 1. utils.py
**Utility functions untuk saving/loading dan data management**

Functions:
- `save_results()` - Save experiment results
- `save_model()` - Save trained models with metadata
- `load_model()` - Load saved models
- `print_section_header()` - Print formatted headers
- `get_class_distribution()` - Get class distribution statistics
- `create_results_dataframe()` - Create results DataFrame
- `compare_scenarios()` - Compare results across scenarios

### 2. preprocessing.py
**Data preprocessing and feature selection methods**

Available Scalers:
- StandardScaler
- RobustScaler
- MinMaxScaler
- Normalizer
- QuantileTransformer
- PowerTransformer

Feature Selection Methods:
- PCA (Principal Component Analysis)
- SelectKBest
- RFE (Recursive Feature Elimination)

Functions:
- `get_all_scalers()` - Get all available scalers
- `apply_scaler()` - Apply scaler to data
- `apply_pca()` - Apply PCA dimensionality reduction
- `apply_feature_selection_kbest()` - SelectKBest feature selection
- `apply_rfe()` - Recursive feature elimination
- `get_preprocessing_configs()` - Get predefined preprocessing configs
- `apply_preprocessing_config()` - Apply complete preprocessing pipeline

### 3. sampling.py
**Imbalance handling methods**

Available Samplers:
- No Sampling
- SMOTE
- ADASYN
- BorderlineSMOTE
- SVMSMOTE
- KMeansSMOTE
- SMOTEENN
- SMOTETomek
- LoRAS-UMAP (Custom implementation)
- Random UnderSampling

Functions:
- `get_all_samplers()` - Get all available samplers
- `apply_sampling()` - Apply sampling method
- `compare_sampling_distributions()` - Compare class distributions

Classes:
- `LoRASUMAP` - Localized Random Affine Shadowsampling with UMAP

### 4. models.py
**Model definitions (baseline, robust, ensemble)**

Model Categories:
- **Baseline Models**: Logistic Regression, Decision Tree, Random Forest, etc.
- **Robust Models**: Tuned XGBoost, LightGBM, CatBoost, HistGradient Boosting
- **Ensemble Models**: Voting, Stacking, Bagging

Functions:
- `get_baseline_models()` - Get baseline models
- `get_robust_models()` - Get state-of-the-art models
- `get_ensemble_models()` - Get ensemble models
- `get_all_models()` - Get all available models

### 5. evaluation.py
**Comprehensive evaluation metrics and functions**

Metrics:
- Accuracy, Precision, Recall, F1-Score
- Balanced Accuracy
- Matthews Correlation Coefficient (MCC)
- AUPRC (Area Under Precision-Recall Curve)
- ROC-AUC
- Confusion Matrix Metrics (Specificity, Sensitivity, PPV, NPV)

Functions:
- `evaluate_model()` - Comprehensive model evaluation
- `cross_validate_model()` - Cross-validation for stability
- `get_confusion_matrix_metrics()` - Extract CM metrics
- `compare_models_statistical()` - Statistical comparison (t-test)
- `print_classification_report()` - Detailed classification report
- `summarize_results()` - Summarize grouped results

### 6. visualization.py
**Plotting functions for results analysis**

Available Plots:
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Metric Comparison (bar charts)
- Multi-Metric Heatmap
- Scenario Comparison
- Feature Importance

Functions:
- `plot_confusion_matrix()` - Plot confusion matrix
- `plot_roc_curve()` - Plot ROC curve
- `plot_precision_recall_curve()` - Plot PR curve
- `plot_metric_comparison()` - Compare metrics across configs
- `plot_multi_metric_heatmap()` - Heatmap of multiple metrics
- `plot_scenario_comparison()` - Compare scenarios
- `plot_feature_importance()` - Plot feature importances

## 🚀 Quick Start

### Import All Modules
```python
import sys
sys.path.insert(0, '../scenario')  # Adjust path as needed

from modules import *
```

### Example: Complete Pipeline
```python
# 1. Load data
import pandas as pd
df = pd.read_csv('data/parkinsons/parkinsons.data')
X = df.drop(['name', 'status'], axis=1).values
y = df['status'].values

# 2. Split data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessing
X_train_scaled, X_test_scaled, scaler = apply_scaler(
    X_train, X_test, scaler_name='RobustScaler'
)

# 4. Sampling
X_train_resampled, y_train_resampled, sampler = apply_sampling(
    X_train_scaled, y_train, sampler_name='SMOTE'
)

# 5. Train Model
models = get_baseline_models()
clf = models['Random Forest']

# 6. Evaluate
results, trained_model, y_pred, y_pred_proba = evaluate_model(
    clf, X_train_resampled, y_train_resampled,
    X_test_scaled, y_test,
    scenario_name="Test", config_name="RF+SMOTE"
)

# 7. Visualize
plot_confusion_matrix(y_test, y_pred)
plot_roc_curve(y_test, y_pred_proba)

# 8. Save
save_model(trained_model, 'RandomForest', 'Test', scaler=scaler)
```

## 📊 Usage in Notebooks

See `comprehensive_parkinsons_scenarios.ipynb` for complete examples of:
- EDA & Problem Analysis
- Multiple Preprocessing Scenarios
- Imbalance Handling Comparison
- Model Comparison (Baseline vs Robust vs Ensemble)
- Statistical Testing
- Comprehensive Visualization

## 🔧 Requirements

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
imbalanced-learn>=0.9.0
xgboost>=1.5.0
lightgbm>=3.3.0  # optional
catboost>=1.0.0  # optional
umap-learn>=0.5.0  # optional
matplotlib>=3.4.0
seaborn>=0.11.0
scipy>=1.7.0
```

## 📝 Notes

- All functions include comprehensive docstrings
- Random states are set for reproducibility
- Error handling included for robustness
- Modular design for easy extension
- Compatible with scikit-learn API

## 🤝 Contributing

To add new features:
1. Add function to appropriate module
2. Update `__init__.py` imports
3. Update this README
4. Add examples in notebook

## 📄 License

Data Science Challenge 2025

---
**Version**: 1.0.0
**Author**: Data Science Team
**Date**: 2024
