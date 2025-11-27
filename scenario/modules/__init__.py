"""
Parkinson's Disease Classification Modules
Author: Data Science Team
Date: 2024

This package contains modular components for comprehensive
Parkinson's Disease classification experiments.

Modules:
--------
- utils: Utility functions for saving/loading results and models
- preprocessing: Data preprocessing and feature selection methods
- sampling: Imbalance handling methods (SMOTE, ADASYN, LoRAS-UMAP, etc.)
- models: Model definitions (baseline, robust, ensemble)
- evaluation: Comprehensive evaluation metrics and functions
- visualization: Plotting functions for results analysis
"""

__version__ = '1.0.0'
__author__ = 'Data Science Team'

# Import main functions for easy access
from .utils import (
    save_results,
    save_model,
    load_model,
    print_section_header,
    get_class_distribution,
    create_results_dataframe,
    compare_scenarios
)

from .preprocessing import (
    get_all_scalers,
    apply_scaler,
    apply_pca,
    apply_feature_selection_kbest,
    apply_rfe,
    get_preprocessing_configs,
    apply_preprocessing_config
)

from .sampling import (
    get_all_samplers,
    apply_sampling,
    compare_sampling_distributions,
    LoRASUMAP
)

from .models import (
    get_baseline_models,
    get_robust_models,
    get_ensemble_models,
    get_all_models
)

from .evaluation import (
    evaluate_model,
    cross_validate_model,
    get_confusion_matrix_metrics,
    compare_models_statistical,
    print_classification_report,
    summarize_results
)

from .visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_metric_comparison,
    plot_multi_metric_heatmap,
    plot_scenario_comparison,
    plot_feature_importance
)

__all__ = [
    # Utils
    'save_results', 'save_model', 'load_model',
    'print_section_header', 'get_class_distribution',
    'create_results_dataframe', 'compare_scenarios',

    # Preprocessing
    'get_all_scalers', 'apply_scaler', 'apply_pca',
    'apply_feature_selection_kbest', 'apply_rfe',
    'get_preprocessing_configs', 'apply_preprocessing_config',

    # Sampling
    'get_all_samplers', 'apply_sampling',
    'compare_sampling_distributions', 'LoRASUMAP',

    # Models
    'get_baseline_models', 'get_robust_models',
    'get_ensemble_models', 'get_all_models',

    # Evaluation
    'evaluate_model', 'cross_validate_model',
    'get_confusion_matrix_metrics', 'compare_models_statistical',
    'print_classification_report', 'summarize_results',

    # Visualization
    'plot_confusion_matrix', 'plot_roc_curve',
    'plot_precision_recall_curve', 'plot_metric_comparison',
    'plot_multi_metric_heatmap', 'plot_scenario_comparison',
    'plot_feature_importance'
]

def print_module_info():
    """Print module information"""
    print(f"Parkinson's Disease Classification Modules v{__version__}")
    print(f"Author: {__author__}")
    print("\nAvailable modules:")
    print("  1. utils - Utility functions")
    print("  2. preprocessing - Data preprocessing")
    print("  3. sampling - Imbalance handling")
    print("  4. models - Model definitions")
    print("  5. evaluation - Model evaluation")
    print("  6. visualization - Result visualization")
    print("\nFor detailed help, use: help(modules.<module_name>)")

if __name__ == "__main__":
    print_module_info()
