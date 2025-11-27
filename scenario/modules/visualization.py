"""
Visualization Functions untuk Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from pathlib import Path


# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix",
                          labels=['Healthy', 'Parkinson\'s'],
                          figsize=(8, 6), save_path=None):
    """
    Plot confusion matrix with annotations

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    title : str
        Plot title
    labels : list
        Class labels
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=labels, yticklabels=labels, ax=ax)

    ax.set_xlabel('Predicted', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_roc_curve(y_true, y_pred_proba, title="ROC Curve",
                   figsize=(8, 6), save_path=None):
    """
    Plot ROC curve

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    from sklearn.metrics import roc_auc_score

    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = roc_auc_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})',
            linewidth=2, color='darkorange')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_precision_recall_curve(y_true, y_pred_proba,
                                title="Precision-Recall Curve",
                                figsize=(8, 6), save_path=None):
    """
    Plot Precision-Recall curve

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    from sklearn.metrics import average_precision_score

    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    auprc = average_precision_score(y_true, y_pred_proba)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(recall, precision, label=f'PR Curve (AUPRC = {auprc:.3f})',
            linewidth=2, color='blue')
    ax.axhline(y=y_true.sum()/len(y_true), color='k', linestyle='--',
              linewidth=1, label='Baseline')

    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_metric_comparison(results_df, metric='F1-Score', group_by='Configuration',
                           title=None, figsize=(14, 6), save_path=None):
    """
    Plot metric comparison across configurations

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results DataFrame
    metric : str
        Metric to plot
    group_by : str
        Column to group by
    title : str, optional
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    if title is None:
        title = f'{metric} Comparison by {group_by}'

    # Calculate statistics
    grouped = results_df.groupby(group_by)[metric].agg(['mean', 'std'])
    grouped = grouped.sort_values('mean', ascending=False)

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(grouped))
    bars = ax.bar(x, grouped['mean'], yerr=grouped['std'],
                  capsize=5, alpha=0.7, edgecolor='black', linewidth=1.5)

    # Color bars by performance
    colors = plt.cm.RdYlGn(grouped['mean'] / grouped['mean'].max())
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    ax.set_xlabel(group_by, fontsize=12, fontweight='bold')
    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index, rotation=45, ha='right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])

    # Add value labels on bars
    for i, (mean, std) in enumerate(zip(grouped['mean'], grouped['std'])):
        ax.text(i, mean + std + 0.02, f'{mean:.3f}',
                ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_multi_metric_heatmap(results_df, metrics=None, group_by='Configuration',
                              title="Multi-Metric Performance Heatmap",
                              figsize=(12, 8), save_path=None):
    """
    Plot heatmap for multiple metrics

    Parameters:
    -----------
    results_df : pd.DataFrame
        Results DataFrame
    metrics : list, optional
        List of metrics to plot
    group_by : str
        Column to group by
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    if metrics is None:
        metrics = ['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']

    # Filter available metrics
    available_metrics = [m for m in metrics if m in results_df.columns]

    # Pivot table
    pivot = results_df.groupby(group_by)[available_metrics].mean()

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(pivot.T, annot=True, fmt='.3f', cmap='YlGnBu',
                cbar_kws={'label': 'Score'}, ax=ax,
                vmin=0, vmax=1, linewidths=0.5)

    ax.set_xlabel(group_by, fontsize=12, fontweight='bold')
    ax.set_ylabel('Metric', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_scenario_comparison(scenario_results_dict, metric='F1-Score',
                            title=None, figsize=(14, 8), save_path=None):
    """
    Plot comparison across different scenarios

    Parameters:
    -----------
    scenario_results_dict : dict
        Dictionary mapping scenario names to results DataFrames
    metric : str
        Metric to plot
    title : str, optional
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    if title is None:
        title = f'{metric} Comparison Across Scenarios'

    # Prepare data
    scenario_stats = []
    for scenario_name, results_df in scenario_results_dict.items():
        if metric in results_df.columns:
            scenario_stats.append({
                'Scenario': scenario_name,
                'Mean': results_df[metric].mean(),
                'Std': results_df[metric].std(),
                'Max': results_df[metric].max(),
                'Min': results_df[metric].min()
            })

    stats_df = pd.DataFrame(scenario_stats)
    stats_df = stats_df.sort_values('Mean', ascending=False)

    fig, ax = plt.subplots(figsize=figsize)

    x = np.arange(len(stats_df))
    width = 0.35

    # Mean bars
    bars1 = ax.bar(x - width/2, stats_df['Mean'], width,
                   label='Mean', alpha=0.8, edgecolor='black')

    # Max bars
    bars2 = ax.bar(x + width/2, stats_df['Max'], width,
                   label='Max', alpha=0.8, edgecolor='black')

    # Error bars on mean
    ax.errorbar(x - width/2, stats_df['Mean'], yerr=stats_df['Std'],
                fmt='none', ecolor='black', capsize=5)

    ax.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(stats_df['Scenario'], rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


def plot_feature_importance(model, feature_names, top_n=20,
                           title="Feature Importance",
                           figsize=(10, 8), save_path=None):
    """
    Plot feature importance from tree-based models

    Parameters:
    -----------
    model : sklearn estimator
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to show
    title : str
        Plot title
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure

    Returns:
    --------
    matplotlib.figure.Figure
    """
    if not hasattr(model, 'feature_importances_'):
        print("Model does not have feature_importances_ attribute")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=figsize)

    ax.barh(range(top_n), importances[indices], align='center')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")

    return fig


if __name__ == "__main__":
    print("Visualization module loaded successfully!")
    print("\nAvailable functions:")
    print("  - plot_confusion_matrix()")
    print("  - plot_roc_curve()")
    print("  - plot_precision_recall_curve()")
    print("  - plot_metric_comparison()")
    print("  - plot_multi_metric_heatmap()")
    print("  - plot_scenario_comparison()")
    print("  - plot_feature_importance()")
