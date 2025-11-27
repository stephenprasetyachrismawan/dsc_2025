"""
Preprocessing Methods untuk Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

import numpy as np
from sklearn.preprocessing import (
    StandardScaler, RobustScaler, MinMaxScaler,
    Normalizer, QuantileTransformer, PowerTransformer
)
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.ensemble import RandomForestClassifier


def get_all_scalers():
    """
    Get dictionary of all available scalers

    Returns:
    --------
    dict : Dictionary mapping scaler names to scaler objects
    """
    scalers = {
        'StandardScaler': StandardScaler(),
        'RobustScaler': RobustScaler(),
        'MinMaxScaler': MinMaxScaler(),
        'Normalizer': Normalizer(),
        'QuantileTransformer': QuantileTransformer(n_quantiles=100, random_state=42),
        'PowerTransformer': PowerTransformer(method='yeo-johnson', standardize=True)
    }
    return scalers


def apply_scaler(X_train, X_test, scaler_name='RobustScaler'):
    """
    Apply scaler to training and test data

    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    scaler_name : str
        Name of scaler to use

    Returns:
    --------
    tuple : (X_train_scaled, X_test_scaled, scaler_object)
    """
    scalers = get_all_scalers()

    if scaler_name not in scalers:
        raise ValueError(f"Unknown scaler: {scaler_name}. Available: {list(scalers.keys())}")

    scaler = scalers[scaler_name]
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, scaler


def apply_pca(X_train, X_test, n_components=None, variance_ratio=0.95):
    """
    Apply PCA dimensionality reduction

    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    n_components : int, optional
        Number of components
    variance_ratio : float
        Variance ratio to preserve if n_components is None

    Returns:
    --------
    tuple : (X_train_pca, X_test_pca, pca_object)
    """
    if n_components is None:
        pca = PCA(n_components=variance_ratio, random_state=42)
    else:
        pca = PCA(n_components=n_components, random_state=42)

    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    print(f"PCA: Reduced from {X_train.shape[1]} to {X_train_pca.shape[1]} features")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")

    return X_train_pca, X_test_pca, pca


def apply_feature_selection_kbest(X_train, X_test, y_train, k=10, score_func=f_classif):
    """
    Apply SelectKBest feature selection

    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    y_train : array-like
        Training labels
    k : int
        Number of top features to select
    score_func : callable
        Scoring function (f_classif or mutual_info_classif)

    Returns:
    --------
    tuple : (X_train_selected, X_test_selected, selector_object, selected_indices)
    """
    selector = SelectKBest(score_func=score_func, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)

    selected_indices = selector.get_support(indices=True)

    print(f"SelectKBest: Selected {k} best features")
    print(f"Selected feature indices: {selected_indices}")

    return X_train_selected, X_test_selected, selector, selected_indices


def apply_rfe(X_train, X_test, y_train, n_features_to_select=10, estimator=None):
    """
    Apply Recursive Feature Elimination

    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    y_train : array-like
        Training labels
    n_features_to_select : int
        Number of features to select
    estimator : sklearn estimator, optional
        Base estimator (default: RandomForestClassifier)

    Returns:
    --------
    tuple : (X_train_rfe, X_test_rfe, rfe_object, selected_indices)
    """
    if estimator is None:
        estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)

    rfe = RFE(estimator=estimator, n_features_to_select=n_features_to_select)
    X_train_rfe = rfe.fit_transform(X_train, y_train)
    X_test_rfe = rfe.transform(X_test)

    selected_indices = np.where(rfe.support_)[0]

    print(f"RFE: Selected {n_features_to_select} features")
    print(f"Selected feature indices: {selected_indices}")
    print(f"Feature ranking: {rfe.ranking_}")

    return X_train_rfe, X_test_rfe, rfe, selected_indices


def get_preprocessing_configs():
    """
    Get predefined preprocessing configurations

    Returns:
    --------
    dict : Dictionary of preprocessing configurations
    """
    configs = {
        'No Preprocessing': {
            'scaler': None,
            'feature_selection': None
        },
        'StandardScaler Only': {
            'scaler': 'StandardScaler',
            'feature_selection': None
        },
        'RobustScaler Only': {
            'scaler': 'RobustScaler',
            'feature_selection': None
        },
        'MinMaxScaler Only': {
            'scaler': 'MinMaxScaler',
            'feature_selection': None
        },
        'RobustScaler + PCA (95%)': {
            'scaler': 'RobustScaler',
            'feature_selection': 'PCA',
            'pca_variance': 0.95
        },
        'RobustScaler + SelectKBest (15)': {
            'scaler': 'RobustScaler',
            'feature_selection': 'SelectKBest',
            'k': 15
        },
        'RobustScaler + RFE (15)': {
            'scaler': 'RobustScaler',
            'feature_selection': 'RFE',
            'n_features': 15
        },
        'PowerTransformer + PCA': {
            'scaler': 'PowerTransformer',
            'feature_selection': 'PCA',
            'pca_variance': 0.90
        }
    }
    return configs


def apply_preprocessing_config(X_train, X_test, y_train, config):
    """
    Apply preprocessing configuration

    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    y_train : array-like
        Training labels
    config : dict
        Preprocessing configuration

    Returns:
    --------
    tuple : (X_train_processed, X_test_processed, preprocessing_objects)
    """
    preprocessing_objects = {}

    # Apply scaling
    if config.get('scaler') is not None:
        X_train, X_test, scaler = apply_scaler(X_train, X_test, config['scaler'])
        preprocessing_objects['scaler'] = scaler
    else:
        preprocessing_objects['scaler'] = None

    # Apply feature selection
    if config.get('feature_selection') == 'PCA':
        variance = config.get('pca_variance', 0.95)
        X_train, X_test, pca = apply_pca(X_train, X_test, variance_ratio=variance)
        preprocessing_objects['feature_selector'] = pca

    elif config.get('feature_selection') == 'SelectKBest':
        k = config.get('k', 15)
        X_train, X_test, selector, _ = apply_feature_selection_kbest(
            X_train, X_test, y_train, k=k
        )
        preprocessing_objects['feature_selector'] = selector

    elif config.get('feature_selection') == 'RFE':
        n_features = config.get('n_features', 15)
        X_train, X_test, rfe, _ = apply_rfe(
            X_train, X_test, y_train, n_features_to_select=n_features
        )
        preprocessing_objects['feature_selector'] = rfe
    else:
        preprocessing_objects['feature_selector'] = None

    return X_train, X_test, preprocessing_objects


if __name__ == "__main__":
    print("Preprocessing module loaded successfully!")
    print("\nAvailable scalers:")
    for name in get_all_scalers().keys():
        print(f"  - {name}")

    print("\nPreprocessing configurations:")
    for name in get_preprocessing_configs().keys():
        print(f"  - {name}")
