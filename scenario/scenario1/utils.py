"""
Utility functions untuk Scenario 1: LoRAS-UMAP
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from sklearn.metrics import (
    f1_score, balanced_accuracy_score, average_precision_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix,
    classification_report
)


def evaluate_classifier(clf, X_train, y_train, X_test, y_test, method_name, clf_name):
    """
    Evaluate classifier dengan multiple metrics
    
    Parameters
    ----------
    clf : estimator
        Classifier yang akan dievaluasi
    X_train, y_train : array-like
        Training data
    X_test, y_test : array-like
        Test data
    method_name : str
        Nama metode sampling
    clf_name : str
        Nama classifier
    
    Returns
    -------
    results : dict
        Dictionary berisi semua metrics
    """
    # Train
    clf.fit(X_train, y_train)
    
    # Predict
    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None
    
    # Calculate metrics
    results = {
        'Classifier': clf_name,
        'Method': method_name,
        'F1-Score': f1_score(y_test, y_pred),
        'Balanced Accuracy': balanced_accuracy_score(y_test, y_pred),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
    
    # Metrics yang memerlukan probability
    if y_pred_proba is not None:
        results['AUPRC'] = average_precision_score(y_test, y_pred_proba)
        results['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
    else:
        results['AUPRC'] = np.nan
        results['ROC-AUC'] = np.nan
    
    return results, y_pred, y_pred_proba


def plot_umap_embeddings(X_original, y_original, X_resampled, y_resampled, 
                         loras_model, title_suffix="", figsize=(16, 6)):
    """
    Visualisasi UMAP embeddings sebelum dan sesudah oversampling
    
    Parameters
    ----------
    X_original, y_original : array-like
        Data original
    X_resampled, y_resampled : array-like
        Data setelah resampling
    loras_model : LoRASUMAP
        Fitted LoRAS-UMAP model
    title_suffix : str
        Suffix untuk title
    figsize : tuple
        Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Get embeddings
    X_embedded_original = loras_model.get_embedded_data()
    
    # Plot 1: Original
    scatter1 = axes[0].scatter(
        X_embedded_original[:, 0], 
        X_embedded_original[:, 1],
        c=y_original,
        cmap='RdYlGn',
        alpha=0.6,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    axes[0].set_title(f'UMAP Embedding - Original {title_suffix}', 
                     fontsize=12, fontweight='bold')
    axes[0].set_xlabel('UMAP 1')
    axes[0].set_ylabel('UMAP 2')
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], label='Class')
    
    # Plot 2: After resampling
    # Transform resampled data
    X_resampled_embedded = loras_model.umap_model.transform(X_resampled)
    
    scatter2 = axes[1].scatter(
        X_resampled_embedded[:, 0],
        X_resampled_embedded[:, 1],
        c=y_resampled,
        cmap='RdYlGn',
        alpha=0.6,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    axes[1].set_title(f'UMAP Embedding - After LoRAS-UMAP {title_suffix}',
                     fontsize=12, fontweight='bold')
    axes[1].set_xlabel('UMAP 1')
    axes[1].set_ylabel('UMAP 2')
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], label='Class')
    
    plt.tight_layout()
    return fig


def plot_performance_comparison(results_df, metrics=['F1-Score', 'Balanced Accuracy', 'AUPRC'],
                                figsize=(14, 6)):
    """
    Plot perbandingan performa rata-rata per metode
    
    Parameters
    ----------
    results_df : DataFrame
        Results dataframe
    metrics : list
        List of metrics to plot
    figsize : tuple
        Figure size
    """
    avg_results = results_df.groupby('Method')[metrics].mean()
    
    fig, ax = plt.subplots(figsize=figsize)
    avg_results.plot(kind='bar', ax=ax, width=0.8, edgecolor='black')
    
    ax.set_title('Performance Comparison Across Methods (Average)', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Sampling Method', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim([0, 1])
    ax.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    return fig


def plot_heatmap_per_method(results_df, method_name, 
                            metrics=['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC'],
                            figsize=(10, 6)):
    """
    Plot heatmap untuk satu metode tertentu
    
    Parameters
    ----------
    results_df : DataFrame
        Results dataframe
    method_name : str
        Nama metode yang akan di-plot
    metrics : list
        List of metrics
    figsize : tuple
        Figure size
    """
    method_data = results_df[results_df['Method'] == method_name]
    pivot_data = method_data.pivot_table(values=metrics, index='Classifier')
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pivot_data.T, annot=True, fmt='.3f', cmap='YlGnBu', 
                cbar_kws={'label': 'Score'}, ax=ax, vmin=0, vmax=1)
    
    ax.set_title(f'Performance Heatmap - {method_name}',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Classifier', fontsize=12)
    ax.set_ylabel('Metric', fontsize=12)
    
    plt.tight_layout()
    return fig


def plot_all_methods_heatmap(results_df,
                             metrics=['F1-Score', 'Balanced Accuracy', 'AUPRC'],
                             figsize=(16, 12)):
    """
    Plot heatmap untuk semua metode dalam satu figure
    
    Parameters
    ----------
    results_df : DataFrame
        Results dataframe
    metrics : list
        List of metrics
    figsize : tuple
        Figure size
    """
    methods = results_df['Method'].unique()
    n_methods = len(methods)
    
    fig, axes = plt.subplots(n_methods, 1, figsize=figsize)
    if n_methods == 1:
        axes = [axes]
    
    for idx, method in enumerate(methods):
        method_data = results_df[results_df['Method'] == method]
        pivot_data = method_data.pivot_table(values=metrics, index='Classifier')
        
        sns.heatmap(pivot_data.T, annot=True, fmt='.3f', cmap='YlGnBu',
                   cbar_kws={'label': 'Score'}, ax=axes[idx], vmin=0, vmax=1)
        
        axes[idx].set_title(f'{method}', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Classifier' if idx == n_methods-1 else '')
        axes[idx].set_ylabel('Metric')
    
    plt.suptitle('Performance Heatmaps - All Methods', fontsize=14, fontweight='bold', y=1.0)
    plt.tight_layout()
    return fig


def save_results(results_df, best_config, output_dir='../../results/scenario1'):
    """
    Save semua hasil ke disk
    
    Parameters
    ----------
    results_df : DataFrame
        Results dataframe
    best_config : dict
        Best configuration dictionary
    output_dir : str or Path
        Output directory
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save comprehensive results
    results_df.to_csv(output_path / 'comprehensive_results.csv', index=False)
    print(f"✓ Saved: {output_path / 'comprehensive_results.csv'}")
    
    # Save average results
    metrics = ['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']
    avg_results = results_df.groupby('Method')[metrics].mean()
    avg_results.to_csv(output_path / 'average_results.csv')
    print(f"✓ Saved: {output_path / 'average_results.csv'}")
    
    # Save best configuration
    with open(output_path / 'best_configuration.json', 'w') as f:
        json.dump(best_config, f, indent=4)
    print(f"✓ Saved: {output_path / 'best_configuration.json'}")
    
    print(f"\n✓ All results saved to: {output_path}")


def print_summary(results_df):
    """
    Print ringkasan hasil eksperimen
    
    Parameters
    ----------
    results_df : DataFrame
        Results dataframe
    """
    print("=" * 80)
    print("SUMMARY - SCENARIO 1: LoRAS-UMAP BASELINE")
    print("=" * 80)
    
    metrics = ['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']
    avg_results = results_df.groupby('Method')[metrics].mean()
    
    print("\n📊 Average Performance per Method:")
    print(avg_results.to_string())
    
    print("\n🏆 Best Performance per Metric:")
    for metric in metrics:
        best_row = results_df.loc[results_df[metric].idxmax()]
        print(f"\n{metric}:")
        print(f"  Method: {best_row['Method']}")
        print(f"  Classifier: {best_row['Classifier']}")
        print(f"  Score: {best_row[metric]:.4f}")
    
    print("\n" + "=" * 80)

