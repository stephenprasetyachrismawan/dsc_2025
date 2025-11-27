"""
Feature Selection Scenario untuk Parkinson's Disease Classification
File: scenario/modules/feature_selection_scenario.py

Scenario ini menguji berbagai metode feature selection untuk:
1. Mengurangi multicollinearity
2. Meningkatkan performa model
3. Meningkatkan interpretability
4. Mengurangi overfitting

Posisi dalam workflow: Setelah Preprocessing, Sebelum Sampling & Modeling
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest, f_classif, mutual_info_classif,
    RFE, RFECV, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import sys
from pathlib import Path

# Import from parent modules
try:
    from preprocessing import get_all_scalers, apply_scaler
    from sampling import get_all_samplers
    from models import get_baseline_models, get_robust_models, get_ensemble_models
except ImportError:
    # If running as standalone, add parent to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from modules.preprocessing import get_all_scalers, apply_scaler
    from modules.sampling import get_all_samplers
    from modules.models import get_baseline_models, get_robust_models, get_ensemble_models

# Helper function to get preprocessor (wrapper for notebook compatibility)
def get_preprocessor(name):
    """Get preprocessor by name - wrapper for notebook compatibility"""
    scalers = get_all_scalers()
    name_mapping = {
        'standard': 'StandardScaler',
        'minmax': 'MinMaxScaler',
        'robust': 'RobustScaler',
        'normalizer': 'Normalizer',
        'quantile': 'QuantileTransformer',
        'power': 'PowerTransformer'
    }
    actual_name = name_mapping.get(name.lower(), name)
    if actual_name in scalers:
        return scalers[actual_name]
    else:
        raise ValueError(f"Unknown preprocessor: {name}. Available: {list(scalers.keys())}")

# Helper function to get sampler (wrapper for notebook compatibility)
def get_sampler(name):
    """Get sampler by name - wrapper for notebook compatibility"""
    if name is None or name.lower() == 'none' or name.lower() == 'no sampling':
        return None
    samplers = get_all_samplers()
    if name in samplers:
        return samplers[name]
    # Try case-insensitive match
    for key in samplers.keys():
        if key.lower() == name.lower() or key.lower().replace(' ', '_') == name.lower():
            return samplers[key]
    raise ValueError(f"Unknown sampler: {name}. Available: {list(samplers.keys())}")

# Helper function to get model (wrapper for notebook compatibility)
def get_model(name):
    """Get model by name from all categories"""
    baseline = get_baseline_models()
    robust = get_robust_models()
    ensemble = get_ensemble_models()
    all_models = {**baseline, **robust, **ensemble}
    if name in all_models:
        return all_models[name]
    name_lower = name.lower()
    for key, model in all_models.items():
        if key.lower() == name_lower:
            return model
    raise ValueError(f"Unknown model: {name}. Available: {list(all_models.keys())}")


def get_feature_selection_methods():
    """
    Get dictionary of all available feature selection methods
    
    Returns:
    --------
    dict : Dictionary mapping method names to method configs
    """
    methods = {
        'No Selection': {
            'type': 'none',
            'description': 'No feature selection (baseline)'
        },
        'SelectKBest (f_classif, k=15)': {
            'type': 'selectkbest',
            'score_func': f_classif,
            'k': 15,
            'description': 'Univariate feature selection using F-test'
        },
        'SelectKBest (f_classif, k=10)': {
            'type': 'selectkbest',
            'score_func': f_classif,
            'k': 10,
            'description': 'Univariate feature selection using F-test (top 10)'
        },
        'SelectKBest (mutual_info, k=15)': {
            'type': 'selectkbest',
            'score_func': mutual_info_classif,
            'k': 15,
            'description': 'Univariate feature selection using mutual information'
        },
        'RFE (RF, n=15)': {
            'type': 'rfe',
            'estimator': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
            'n_features': 15,
            'description': 'Recursive Feature Elimination with Random Forest'
        },
        'RFE (RF, n=10)': {
            'type': 'rfe',
            'estimator': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
            'n_features': 10,
            'description': 'Recursive Feature Elimination with Random Forest (top 10)'
        },
        'RFE (LR, n=15)': {
            'type': 'rfe',
            'estimator': LogisticRegression(random_state=42, max_iter=1000),
            'n_features': 15,
            'description': 'Recursive Feature Elimination with Logistic Regression'
        },
        'RFECV (RF, cv=5)': {
            'type': 'rfecv',
            'estimator': RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
            'cv': 5,
            'description': 'RFE with Cross-Validation (optimal features)'
        },
        'SelectFromModel (RF)': {
            'type': 'selectfrommodel',
            'estimator': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'threshold': 'median',
            'description': 'Feature selection based on feature importance'
        },
        'PCA (95% variance)': {
            'type': 'pca',
            'variance_ratio': 0.95,
            'description': 'Principal Component Analysis (dimensionality reduction)'
        },
        'PCA (90% variance)': {
            'type': 'pca',
            'variance_ratio': 0.90,
            'description': 'Principal Component Analysis (90% variance)'
        }
    }
    return methods


def apply_feature_selection(X_train, X_test, y_train, method_name, method_config):
    """
    Apply feature selection method
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    X_test : array-like
        Test features
    y_train : array-like
        Training labels
    method_name : str
        Name of feature selection method
    method_config : dict
        Configuration for the method
    
    Returns:
    --------
    tuple : (X_train_selected, X_test_selected, selector_object, selected_features_info)
    """
    method_type = method_config['type']
    selector = None
    selected_features_info = {
        'method': method_name,
        'n_features_before': X_train.shape[1],
        'n_features_after': None,
        'selected_indices': None,
        'feature_names': None
    }
    
    if method_type == 'none':
        # No feature selection
        selected_features_info['n_features_after'] = X_train.shape[1]
        selected_features_info['selected_indices'] = list(range(X_train.shape[1]))
        return X_train, X_test, None, selected_features_info
    
    elif method_type == 'selectkbest':
        selector = SelectKBest(
            score_func=method_config['score_func'],
            k=method_config['k']
        )
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        selected_indices = selector.get_support(indices=True)
        
        selected_features_info['n_features_after'] = len(selected_indices)
        selected_features_info['selected_indices'] = selected_indices.tolist()
        selected_features_info['scores'] = selector.scores_[selected_indices].tolist()
        
        return X_train_selected, X_test_selected, selector, selected_features_info
    
    elif method_type == 'rfe':
        selector = RFE(
            estimator=method_config['estimator'],
            n_features_to_select=method_config['n_features'],
            step=1
        )
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        selected_indices = np.where(selector.support_)[0]
        
        selected_features_info['n_features_after'] = len(selected_indices)
        selected_features_info['selected_indices'] = selected_indices.tolist()
        selected_features_info['ranking'] = selector.ranking_.tolist()
        
        return X_train_selected, X_test_selected, selector, selected_features_info
    
    elif method_type == 'rfecv':
        selector = RFECV(
            estimator=method_config['estimator'],
            step=1,
            cv=StratifiedKFold(method_config['cv'], shuffle=True, random_state=42),
            scoring='f1',
            n_jobs=-1
        )
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_test_selected = selector.transform(X_test)
        selected_indices = np.where(selector.support_)[0]
        
        selected_features_info['n_features_after'] = len(selected_indices)
        selected_features_info['selected_indices'] = selected_indices.tolist()
        selected_features_info['optimal_n_features'] = selector.n_features_
        if hasattr(selector, 'cv_results_'):
            selected_features_info['cv_scores'] = selector.cv_results_['mean_test_score'].tolist()
        
        return X_train_selected, X_test_selected, selector, selected_features_info
    
    elif method_type == 'selectfrommodel':
        estimator = method_config['estimator']
        estimator.fit(X_train, y_train)
        
        selector = SelectFromModel(
            estimator=estimator,
            threshold=method_config['threshold'],
            prefit=True
        )
        X_train_selected = selector.transform(X_train)
        X_test_selected = selector.transform(X_test)
        selected_indices = np.where(selector.get_support())[0]
        
        selected_features_info['n_features_after'] = len(selected_indices)
        selected_features_info['selected_indices'] = selected_indices.tolist()
        if hasattr(estimator, 'feature_importances_'):
            selected_features_info['importances'] = estimator.feature_importances_[selected_indices].tolist()
        
        return X_train_selected, X_test_selected, selector, selected_features_info
    
    elif method_type == 'pca':
        # Determine number of components
        pca_temp = PCA()
        pca_temp.fit(X_train)
        cumsum_variance = np.cumsum(pca_temp.explained_variance_ratio_)
        n_components = np.argmax(cumsum_variance >= method_config['variance_ratio']) + 1
        
        selector = PCA(n_components=n_components, random_state=42)
        X_train_selected = selector.fit_transform(X_train)
        X_test_selected = selector.transform(X_test)
        
        selected_features_info['n_features_after'] = n_components
        selected_features_info['explained_variance_ratio'] = selector.explained_variance_ratio_.tolist()
        selected_features_info['cumulative_variance'] = np.cumsum(selector.explained_variance_ratio_).tolist()
        
        return X_train_selected, X_test_selected, selector, selected_features_info
    
    else:
        raise ValueError(f"Unknown feature selection method type: {method_type}")


def run_feature_selection_scenario(X_train, X_test, y_train, y_test, 
                                   feature_names=None,
                                   best_preprocessor='power',
                                   best_sampler='No Sampling',
                                   best_model='Gradient Boosting',
                                   evaluate_model_func=None):
    """
    Run comprehensive feature selection scenario
    
    Parameters:
    -----------
    X_train, X_test, y_train, y_test : array-like
        Training and test data
    feature_names : list, optional
        Names of features
    best_preprocessor : str
        Best preprocessor from Scenario 1
    best_sampler : str
        Best sampler from Scenario 2
    best_model : str
        Best model from Scenario 3/4/5
    evaluate_model_func : callable, optional
        Function to evaluate model (if None, will use default)
    
    Returns:
    --------
    pd.DataFrame : Results comparison
    """
    print("=" * 80)
    print("FEATURE SELECTION SCENARIO")
    print("=" * 80)
    print(f"\nTesting feature selection methods with:")
    print(f"  Preprocessor: {best_preprocessor}")
    print(f"  Sampler: {best_sampler}")
    print(f"  Model: {best_model}")
    print(f"  Original features: {X_train.shape[1]}")
    
    # Get feature selection methods
    fs_methods = get_feature_selection_methods()
    
    # Apply preprocessing
    preprocessor = get_preprocessor(best_preprocessor)
    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)
    
    # Apply sampling
    sampler = get_sampler(best_sampler)
    if sampler is not None:
        X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_prep, y_train)
    else:
        X_train_balanced = X_train_prep
        y_train_balanced = y_train
    
    results = []
    
    for idx, (method_name, method_config) in enumerate(fs_methods.items()):
        print(f"\n[{idx+1}/{len(fs_methods)}] Testing: {method_name}...")
        
        try:
            # Apply feature selection
            X_train_fs, X_test_fs, selector, fs_info = apply_feature_selection(
                X_train_balanced, X_test_prep, y_train_balanced,
                method_name, method_config
            )
            
            print(f"  Features: {fs_info['n_features_before']} -> {fs_info['n_features_after']}")
            
            # Train model
            model = get_model(best_model)
            model.fit(X_train_fs, y_train_balanced)
            
            # Evaluate - use provided function or default
            if evaluate_model_func is not None:
                metrics = evaluate_model_func(model, X_test_fs, y_test)
            else:
                # Default evaluation (simple)
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                y_pred = model.predict(X_test_fs)
                y_pred_proba = None
                if hasattr(model, 'predict_proba'):
                    try:
                        y_pred_proba = model.predict_proba(X_test_fs)[:, 1]
                    except:
                        pass
                
                metrics = {
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
                    'recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
                    'f1': f1_score(y_test, y_pred, average='binary', zero_division=0),
                    'roc_auc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0.5,
                    'balanced_accuracy': 0.0,
                    'mcc': 0.0,
                    'specificity': 0.0,
                    'auprc': 0.0,
                    'brier_score': 1.0
                }
            
            # Store results
            result = {
                'Method': method_name,
                'N_Features': fs_info['n_features_after'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'Specificity': metrics.get('specificity', 0.0),
                'F1-Score': metrics['f1'],
                'Balanced_Acc': metrics.get('balanced_accuracy', 0.0),
                'MCC': metrics.get('mcc', 0.0),
                'ROC-AUC': metrics['roc_auc'],
                'AUPRC': metrics.get('auprc', 0.0),
                'Brier': metrics.get('brier_score', 1.0)
            }
            results.append(result)
            
            print(f"  F1: {metrics['f1']:.4f} | MCC: {metrics.get('mcc', 0.0):.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
            
        except Exception as e:
            print(f"  Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create results DataFrame
    results_df = pd.DataFrame(results).sort_values('F1-Score', ascending=False)
    
    print("\n" + "="*80)
    print("FEATURE SELECTION RESULTS:")
    print("="*80)
    print(results_df.to_string(index=False))
    
    return results_df


if __name__ == "__main__":
    # Example usage
    print("Feature Selection Scenario Module")
    print("This module should be integrated into the main notebook")
    print("\nUsage:")
    print("  from feature_selection_scenario import run_feature_selection_scenario")
    print("  results_df = run_feature_selection_scenario(X_train, X_test, y_train, y_test)")

