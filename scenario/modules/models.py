"""
Model Definitions untuk Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier,
    VotingClassifier, StackingClassifier, BaggingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from xgboost import XGBClassifier

# Try import LightGBM and CatBoost
try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


def get_baseline_models(random_state=42):
    """
    Get baseline models with default parameters

    Parameters:
    -----------
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary mapping model names to model objects
    """
    models = {
        'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000),
        'Ridge Classifier': RidgeClassifier(random_state=random_state),
        'Decision Tree': DecisionTreeClassifier(random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=random_state, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_state),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=random_state, eval_metric='logloss', n_jobs=-1),
        'SVM (RBF)': SVC(probability=True, random_state=random_state, kernel='rbf'),
        'SVM (Linear)': SVC(probability=True, random_state=random_state, kernel='linear'),
        'Naive Bayes': GaussianNB(),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'LDA': LinearDiscriminantAnalysis()
    }

    return models


def get_robust_models(random_state=42):
    """
    Get robust models (state-of-the-art)

    Parameters:
    -----------
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary mapping model names to model objects
    """
    models = {
        'XGBoost (Tuned)': XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric='logloss',
            n_jobs=-1
        ),
        'Gradient Boosting (Tuned)': GradientBoostingClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=random_state
        ),
        'Random Forest (Tuned)': RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        ),
        'HistGradient Boosting': HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=5,
            random_state=random_state
        )
    }

    # Add LightGBM if available
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=31,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )

    # Add CatBoost if available
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.05,
            random_state=random_state,
            verbose=False
        )

    return models


def get_ensemble_models(base_models=None, random_state=42):
    """
    Get ensemble models

    Parameters:
    -----------
    base_models : list of tuples, optional
        List of (name, estimator) tuples for ensemble
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary mapping model names to model objects
    """
    if base_models is None:
        # Default base models for ensemble
        base_models = [
            ('rf', RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, random_state=random_state, eval_metric='logloss', n_jobs=-1)),
            ('gb', GradientBoostingClassifier(n_estimators=100, random_state=random_state))
        ]

    models = {
        'Voting Classifier (Hard)': VotingClassifier(
            estimators=base_models,
            voting='hard',
            n_jobs=-1
        ),
        'Voting Classifier (Soft)': VotingClassifier(
            estimators=base_models,
            voting='soft',
            n_jobs=-1
        ),
        'Stacking Classifier': StackingClassifier(
            estimators=base_models,
            final_estimator=LogisticRegression(random_state=random_state, max_iter=1000),
            n_jobs=-1
        ),
        'Bagging (RF)': BaggingClassifier(
            estimator=RandomForestClassifier(n_estimators=50, random_state=random_state),
            n_estimators=10,
            random_state=random_state,
            n_jobs=-1
        ),
        'Bagging (XGB)': BaggingClassifier(
            estimator=XGBClassifier(n_estimators=50, random_state=random_state, eval_metric='logloss'),
            n_estimators=10,
            random_state=random_state,
            n_jobs=-1
        )
    }

    return models


def get_model_by_category(category='baseline', random_state=42):
    """
    Get models by category

    Parameters:
    -----------
    category : str
        Category: 'baseline', 'robust', or 'ensemble'
    random_state : int
        Random seed

    Returns:
    --------
    dict : Dictionary of models
    """
    if category == 'baseline':
        return get_baseline_models(random_state)
    elif category == 'robust':
        return get_robust_models(random_state)
    elif category == 'ensemble':
        return get_ensemble_models(random_state=random_state)
    else:
        raise ValueError(f"Unknown category: {category}")


def get_all_models(random_state=42):
    """
    Get all available models

    Parameters:
    -----------
    random_state : int
        Random seed

    Returns:
    --------
    dict : Dictionary mapping model names to model objects
    """
    all_models = {}

    # Baseline models
    all_models.update(get_baseline_models(random_state))

    # Robust models
    all_models.update(get_robust_models(random_state))

    # Ensemble models
    all_models.update(get_ensemble_models(random_state=random_state))

    return all_models


def print_model_info(model):
    """
    Print model information

    Parameters:
    -----------
    model : sklearn estimator
        Model object
    """
    print(f"Model: {model.__class__.__name__}")
    print(f"Parameters: {model.get_params()}")


if __name__ == "__main__":
    print("Models module loaded successfully!")
    print(f"\nLightGBM available: {LIGHTGBM_AVAILABLE}")
    print(f"CatBoost available: {CATBOOST_AVAILABLE}")

    print("\nBaseline Models:")
    for name in get_baseline_models().keys():
        print(f"  - {name}")

    print("\nRobust Models:")
    for name in get_robust_models().keys():
        print(f"  - {name}")

    print("\nEnsemble Models:")
    for name in get_ensemble_models().keys():
        print(f"  - {name}")

    print(f"\nTotal models available: {len(get_all_models())}")
