"""
Evaluation Functions untuk Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

import numpy as np
import pandas as pd
import time
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from scipy.stats import ttest_rel, wilcoxon


def evaluate_model(clf, X_train, y_train, X_test, y_test,
                   scenario_name="", config_name="", verbose=True):
    """
    Comprehensive model evaluation with all metrics

    Parameters:
    -----------
    clf : sklearn estimator
        Classifier to evaluate
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    X_test : array-like
        Test features
    y_test : array-like
        Test labels
    scenario_name : str
        Scenario name
    config_name : str
        Configuration name
    verbose : bool
        Print progress

    Returns:
    --------
    tuple : (results_dict, trained_model, y_pred, y_pred_proba)
    """
    start_time = time.time()

    try:
        # Train
        if verbose:
            print(f"  Training {clf.__class__.__name__}...", end=" ")

        clf.fit(X_train, y_train)
        train_time = time.time() - start_time

        # Predict
        y_pred = clf.predict(X_test)
        y_pred_proba = None
        
        # Get probability predictions
        # Check if this is Voting Classifier with hard voting first
        from sklearn.ensemble import VotingClassifier
        if isinstance(clf, VotingClassifier) and clf.voting == 'hard':
            # For hard voting, VotingClassifier doesn't have predict_proba
            # Use probabilities from base estimators instead
            try:
                probas = []
                # Try named_estimators_ first (available after fit)
                if hasattr(clf, 'named_estimators_'):
                    estimators_dict = clf.named_estimators_
                # Fallback to estimators_ if named_estimators_ not available
                elif hasattr(clf, 'estimators_'):
                    estimators_dict = {f'est_{i}': est for i, est in enumerate(clf.estimators_)}
                else:
                    estimators_dict = {}
                
                for name, estimator in estimators_dict.items():
                    if hasattr(estimator, 'predict_proba'):
                        try:
                            proba = estimator.predict_proba(X_test)[:, 1]
                            probas.append(proba)
                        except Exception:
                            continue
                
                if probas:
                    y_pred_proba = np.mean(probas, axis=0)
            except Exception as e:
                if verbose:
                    print(f"  Warning: Could not get probabilities from base estimators: {e}")
                y_pred_proba = None
        else:
            # For other models, try standard predict_proba
            try:
                if hasattr(clf, 'predict_proba'):
                    y_pred_proba = clf.predict_proba(X_test)[:, 1]
            except (AttributeError, ValueError, TypeError) as e:
                if verbose:
                    print(f"  Warning: Could not get probabilities: {e}")
                y_pred_proba = None

        # Calculate all metrics
        results = {
            'Scenario': scenario_name,
            'Configuration': config_name,
            'Classifier': clf.__class__.__name__,

            # Basic metrics
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, zero_division=0),

            # Advanced metrics
            'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
            'MCC': matthews_corrcoef(y_test, y_pred),

            # Training metadata
            'Training Time (s)': train_time,
            'n_train_samples': len(y_train),
            'n_test_samples': len(y_test)
        }

        # Probability-based metrics
        if y_pred_proba is not None and len(y_pred_proba) > 0:
            try:
                results['AUPRC'] = average_precision_score(y_test, y_pred_proba)
                results['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
            except ValueError as e:
                # Handle edge cases (e.g., all predictions are same class)
                if verbose:
                    print(f"  Warning: Could not calculate probability metrics: {e}")
                results['AUPRC'] = np.nan
                results['ROC-AUC'] = np.nan
        else:
            results['AUPRC'] = np.nan
            results['ROC-AUC'] = np.nan

        if verbose:
            print(f"F1={results['F1-Score']:.3f}, Time={train_time:.2f}s")

        return results, clf, y_pred, y_pred_proba

    except Exception as e:
        if verbose:
            print(f"ERROR: {str(e)}")

        # Return placeholder results
        results = {
            'Scenario': scenario_name,
            'Configuration': config_name,
            'Classifier': clf.__class__.__name__ if hasattr(clf, '__class__') else 'Unknown',
            'Accuracy': np.nan,
            'Precision': np.nan,
            'Recall': np.nan,
            'F1-Score': np.nan,
            'Balanced Accuracy': np.nan,
            'MCC': np.nan,
            'AUPRC': np.nan,
            'ROC-AUC': np.nan,
            'Training Time (s)': np.nan,
            'n_train_samples': len(y_train) if y_train is not None else 0,
            'n_test_samples': len(y_test) if y_test is not None else 0,
            'Error': str(e)
        }

        return results, None, None, None


def cross_validate_model(clf, X, y, cv=5, scoring=None, verbose=True):
    """
    Perform cross-validation for model stability

    Parameters:
    -----------
    clf : sklearn estimator
        Classifier to evaluate
    X : array-like
        Features
    y : array-like
        Labels
    cv : int
        Number of folds
    scoring : list of str, optional
        Scoring metrics
    verbose : bool
        Print progress

    Returns:
    --------
    dict : Cross-validation results
    """
    if scoring is None:
        scoring = ['f1', 'balanced_accuracy', 'roc_auc', 'precision', 'recall']

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    cv_results = {}

    for metric in scoring:
        try:
            scores = cross_val_score(clf, X, y, cv=skf, scoring=metric, n_jobs=-1)
            cv_results[f'{metric}_mean'] = scores.mean()
            cv_results[f'{metric}_std'] = scores.std()
            cv_results[f'{metric}_scores'] = scores

            if verbose:
                print(f"  {metric}: {scores.mean():.4f} (+/- {scores.std():.4f})")

        except Exception as e:
            if verbose:
                print(f"  {metric}: ERROR - {str(e)}")
            cv_results[f'{metric}_mean'] = np.nan
            cv_results[f'{metric}_std'] = np.nan

    return cv_results


def get_confusion_matrix_metrics(y_true, y_pred):
    """
    Calculate metrics from confusion matrix

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels

    Returns:
    --------
    dict : Confusion matrix metrics
    """
    cm = confusion_matrix(y_true, y_pred)

    # For binary classification
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()

        metrics = {
            'True Negatives': int(tn),
            'False Positives': int(fp),
            'False Negatives': int(fn),
            'True Positives': int(tp),
            'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'Sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'PPV': tp / (tp + fp) if (tp + fp) > 0 else 0,  # Positive Predictive Value
            'NPV': tn / (tn + fn) if (tn + fn) > 0 else 0   # Negative Predictive Value
        }

        return metrics

    return {}


def compare_models_statistical(results_dict, metric='F1-Score'):
    """
    Statistical comparison between models using paired t-test

    Parameters:
    -----------
    results_dict : dict
        Dictionary mapping model names to lists of scores
    metric : str
        Metric to compare

    Returns:
    --------
    pd.DataFrame : Pairwise comparison results
    """
    import itertools

    model_names = list(results_dict.keys())
    comparisons = []

    for model1, model2 in itertools.combinations(model_names, 2):
        scores1 = results_dict[model1]
        scores2 = results_dict[model2]

        # Paired t-test
        if len(scores1) == len(scores2) and len(scores1) > 1:
            t_stat, p_value = ttest_rel(scores1, scores2)

            comparisons.append({
                'Model 1': model1,
                'Model 2': model2,
                'Model 1 Mean': np.mean(scores1),
                'Model 2 Mean': np.mean(scores2),
                'Difference': np.mean(scores1) - np.mean(scores2),
                't-statistic': t_stat,
                'p-value': p_value,
                'Significant (α=0.05)': 'Yes' if p_value < 0.05 else 'No'
            })

    comparison_df = pd.DataFrame(comparisons)
    comparison_df = comparison_df.sort_values('p-value')

    return comparison_df


def print_classification_report(y_true, y_pred, target_names=None):
    """
    Print detailed classification report

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    target_names : list of str, optional
        Target class names
    """
    if target_names is None:
        target_names = ['Healthy', 'Parkinson\'s']

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=target_names))

    # Confusion matrix metrics
    cm_metrics = get_confusion_matrix_metrics(y_true, y_pred)
    if cm_metrics:
        print("\nConfusion Matrix Metrics:")
        for key, value in cm_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


def summarize_results(results_df, group_by='Configuration', metrics=None):
    """
    Summarize results by grouping

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results DataFrame
    group_by : str or list
        Column(s) to group by
    metrics : list of str, optional
        Metrics to summarize

    Returns:
    --------
    pd.DataFrame : Summary DataFrame
    """
    if metrics is None:
        metrics = ['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']

    # Filter available metrics
    available_metrics = [m for m in metrics if m in results_df.columns]

    summary = results_df.groupby(group_by)[available_metrics].agg(['mean', 'std', 'min', 'max'])

    return summary


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")
    print("\nAvailable functions:")
    print("  - evaluate_model()")
    print("  - cross_validate_model()")
    print("  - get_confusion_matrix_metrics()")
    print("  - compare_models_statistical()")
    print("  - print_classification_report()")
    print("  - summarize_results()")
