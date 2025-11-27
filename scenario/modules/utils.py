"""
Utility Functions untuk Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
from collections import Counter
from datetime import datetime

def save_results(results_df, scenario_name, output_dir='../../results/scenario'):
    """
    Save hasil eksperimen ke disk

    Parameters:
    -----------
    results_df : pd.DataFrame
        DataFrame berisi hasil evaluasi
    scenario_name : str
        Nama scenario
    output_dir : str
        Directory output

    Returns:
    --------
    dict : Best configuration
    """
    output_path = Path(output_dir) / scenario_name.lower().replace(' ', '_').replace(':', '')
    output_path.mkdir(parents=True, exist_ok=True)

    # Save comprehensive results
    results_df.to_csv(output_path / 'results.csv', index=False)
    print(f"Saved: {output_path / 'results.csv'}")

    # Save summary statistics
    metrics = ['F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']
    available_metrics = [m for m in metrics if m in results_df.columns]

    if 'Configuration' in results_df.columns:
        summary = results_df.groupby('Configuration')[available_metrics].agg(['mean', 'std'])
        summary.to_csv(output_path / 'summary_stats.csv')
        print(f"Saved: {output_path / 'summary_stats.csv'}")

    # Find and save best configuration
    if len(results_df) > 0 and 'F1-Score' in results_df.columns:
        best_idx = results_df['F1-Score'].idxmax()
        best_row = results_df.loc[best_idx]

        best_config = {
            'scenario': scenario_name,
            'timestamp': datetime.now().isoformat(),
            'best_configuration': best_row.get('Configuration', 'N/A'),
            'best_classifier': best_row.get('Classifier', 'N/A'),
            'metrics': {m: float(best_row[m]) for m in available_metrics if m in best_row}
        }

        with open(output_path / 'best_config.json', 'w') as f:
            json.dump(best_config, f, indent=4)
        print(f"Saved: {output_path / 'best_config.json'}")

        return best_config

    return None


def save_model(model, model_name, scenario_name, scaler=None,
               config=None, output_dir='../../results/scenario'):
    """
    Save trained model beserta metadata

    Parameters:
    -----------
    model : sklearn model
        Trained model
    model_name : str
        Nama model
    scenario_name : str
        Nama scenario
    scaler : sklearn scaler, optional
        Scaler yang digunakan
    config : dict, optional
        Configuration dictionary
    output_dir : str
        Directory output
    """
    output_path = Path(output_dir) / scenario_name.lower().replace(' ', '_').replace(':', '') / 'models'
    output_path.mkdir(parents=True, exist_ok=True)

    # Package model dengan metadata
    model_package = {
        'model': model,
        'scaler': scaler,
        'model_name': model_name,
        'scenario': scenario_name,
        'config': config,
        'timestamp': datetime.now().isoformat(),
        'framework': 'scikit-learn'
    }

    # Save model
    filename = output_path / f"{model_name.lower().replace(' ', '_')}.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(model_package, f)

    print(f"Model saved: {filename}")
    return filename


def load_model(model_path):
    """
    Load saved model

    Parameters:
    -----------
    model_path : str or Path
        Path ke model file

    Returns:
    --------
    dict : Model package
    """
    with open(model_path, 'rb') as f:
        model_package = pickle.load(f)
    return model_package


def print_section_header(title, width=80):
    """Print formatted section header"""
    print("\n" + "=" * width)
    print(f" {title} ".center(width, "="))
    print("=" * width + "\n")


def print_subsection(title, width=80):
    """Print formatted subsection"""
    print("\n" + "-" * width)
    print(f" {title} ")
    print("-" * width)


def format_duration(seconds):
    """Format duration in seconds to readable string"""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def get_class_distribution(y):
    """Get class distribution statistics"""
    counter = Counter(y)
    total = len(y)

    distribution = {}
    for label, count in sorted(counter.items()):
        distribution[f"Class {label}"] = {
            'count': count,
            'percentage': (count / total) * 100
        }

    # Calculate imbalance ratio
    if len(counter) == 2:
        majority = max(counter.values())
        minority = min(counter.values())
        distribution['imbalance_ratio'] = majority / minority

    return distribution


def create_results_dataframe(results_list):
    """
    Create comprehensive results DataFrame from list of result dicts

    Parameters:
    -----------
    results_list : list
        List of result dictionaries

    Returns:
    --------
    pd.DataFrame : Results DataFrame
    """
    if not results_list:
        return pd.DataFrame()

    df = pd.DataFrame(results_list)

    # Reorder columns for better readability
    priority_cols = ['Scenario', 'Configuration', 'Classifier',
                     'F1-Score', 'Balanced Accuracy', 'AUPRC', 'ROC-AUC', 'MCC']

    existing_priority = [col for col in priority_cols if col in df.columns]
    other_cols = [col for col in df.columns if col not in existing_priority]

    df = df[existing_priority + other_cols]

    return df


def compare_scenarios(results_dict, metric='F1-Score'):
    """
    Compare performance across different scenarios

    Parameters:
    -----------
    results_dict : dict
        Dictionary mapping scenario names to results DataFrames
    metric : str
        Metric to compare

    Returns:
    --------
    pd.DataFrame : Comparison DataFrame
    """
    comparison_data = []

    for scenario_name, results_df in results_dict.items():
        if metric in results_df.columns:
            comparison_data.append({
                'Scenario': scenario_name,
                f'{metric}_Mean': results_df[metric].mean(),
                f'{metric}_Std': results_df[metric].std(),
                f'{metric}_Max': results_df[metric].max(),
                f'{metric}_Min': results_df[metric].min(),
                'Best_Config': results_df.loc[results_df[metric].idxmax(), 'Configuration'] if 'Configuration' in results_df.columns else 'N/A'
            })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values(f'{metric}_Mean', ascending=False)

    return comparison_df


if __name__ == "__main__":
    print("Utils module loaded successfully!")
    print("Available functions:")
    print("  - save_results()")
    print("  - save_model()")
    print("  - load_model()")
    print("  - print_section_header()")
    print("  - get_class_distribution()")
    print("  - create_results_dataframe()")
    print("  - compare_scenarios()")
