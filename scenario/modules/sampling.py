"""
Sampling Methods untuk Imbalance Handling - Parkinson's Disease Classification
Author: Data Science Team
Date: 2024
"""

import numpy as np
from collections import Counter
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import (
    SMOTE, ADASYN, BorderlineSMOTE, SVMSMOTE, KMeansSMOTE, RandomOverSampler
)
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.under_sampling import RandomUnderSampler, TomekLinks

# UMAP
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


class LoRASUMAP:
    """
    LoRAS-UMAP: Localized Random Affine Shadowsampling with UMAP

    Algoritma custom untuk oversampling dengan UMAP embedding
    """

    def __init__(self, n_neighbors=15, min_dist=0.1, n_components=2,
                 sampling_strategy='auto', k_neighbors=5, random_state=42,
                 noise_scale=0.01):
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.n_components = n_components
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state
        self.noise_scale = noise_scale

        if UMAP_AVAILABLE:
            self.umap_model = umap.UMAP(
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                n_components=n_components,
                random_state=random_state
            )
        else:
            self.umap_model = None

        self.X_embedded_ = None
        self.minority_class_ = None

    def _calculate_n_synthetic(self, y):
        """Calculate number of synthetic samples needed"""
        class_counts = Counter(y)
        self.minority_class_ = min(class_counts, key=class_counts.get)
        majority_count = max(class_counts.values())
        minority_count = class_counts[self.minority_class_]

        if self.sampling_strategy == 'auto':
            n_synthetic = majority_count - minority_count
        elif isinstance(self.sampling_strategy, float):
            n_synthetic = int(majority_count * self.sampling_strategy) - minority_count
        else:
            raise ValueError("sampling_strategy must be 'auto' or float")

        return max(0, n_synthetic)

    def fit_resample(self, X, y):
        """
        Fit and resample data using LoRAS-UMAP

        Parameters:
        -----------
        X : array-like
            Training features
        y : array-like
            Training labels

        Returns:
        --------
        tuple : (X_resampled, y_resampled)
        """
        if not UMAP_AVAILABLE:
            print("Warning: UMAP not available, falling back to SMOTE")
            smote = SMOTE(random_state=self.random_state, k_neighbors=min(self.k_neighbors, len(X)-1))
            return smote.fit_resample(X, y)

        np.random.seed(self.random_state)
        n_synthetic = self._calculate_n_synthetic(y)

        if n_synthetic == 0:
            return X, y

        # UMAP Embedding
        X_embedded = self.umap_model.fit_transform(X)
        self.X_embedded_ = X_embedded

        # Separate minority class
        minority_mask = y == self.minority_class_
        X_minority = X[minority_mask]
        X_minority_embedded = X_embedded[minority_mask]

        # Local Region Identification
        k = min(self.k_neighbors + 1, len(X_minority))
        nn_model = NearestNeighbors(n_neighbors=k)
        nn_model.fit(X_minority_embedded)
        distances, indices = nn_model.kneighbors(X_minority_embedded)

        # Adaptive Shadowsampling
        synthetic_samples = []
        for i in range(n_synthetic):
            idx = np.random.randint(0, len(X_minority))
            sample = X_minority[idx]

            if len(indices[idx]) > 1:
                neighbor_idx = np.random.choice(indices[idx][1:])
                neighbor = X_minority[neighbor_idx]
            else:
                neighbor = sample

            alpha = np.random.random()
            synthetic = sample + alpha * (neighbor - sample)
            noise = np.random.normal(0, self.noise_scale, size=synthetic.shape)
            synthetic = synthetic + noise
            synthetic_samples.append(synthetic)

        X_synthetic = np.array(synthetic_samples)
        y_synthetic = np.full(n_synthetic, self.minority_class_)

        X_resampled = np.vstack([X, X_synthetic])
        y_resampled = np.concatenate([y, y_synthetic])

        return X_resampled, y_resampled


def get_all_samplers(random_state=42):
    """
    Get dictionary of all available sampling methods

    Parameters:
    -----------
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    dict : Dictionary mapping sampler names to sampler objects
    """
    samplers = {
        'No Sampling': None,
        'SMOTE': SMOTE(random_state=random_state, k_neighbors=5),
        'ADASYN': ADASYN(random_state=random_state, n_neighbors=5),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=random_state, k_neighbors=5),
        'SVMSMOTE': SVMSMOTE(random_state=random_state, k_neighbors=5),
        'KMeansSMOTE': KMeansSMOTE(random_state=random_state, k_neighbors=5, cluster_balance_threshold=0.1),
        'SMOTEENN': SMOTEENN(random_state=random_state),
        'SMOTETomek': SMOTETomek(random_state=random_state),
        'TomekLinks': TomekLinks(),
        'LoRAS-UMAP': LoRASUMAP(random_state=random_state),
        'Random OverSampling': RandomOverSampler(random_state=random_state, sampling_strategy='auto'),
        'Random UnderSampling': RandomUnderSampler(random_state=random_state, sampling_strategy='auto')
    }

    return samplers


def apply_sampling(X_train, y_train, sampler_name='SMOTE', random_state=42):
    """
    Apply sampling method to training data

    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    sampler_name : str
        Name of sampler to use
    random_state : int
        Random seed

    Returns:
    --------
    tuple : (X_resampled, y_resampled, sampler_object)
    """
    samplers = get_all_samplers(random_state=random_state)

    if sampler_name not in samplers:
        raise ValueError(f"Unknown sampler: {sampler_name}. Available: {list(samplers.keys())}")

    sampler = samplers[sampler_name]

    if sampler is None:
        # No sampling
        return X_train, y_train, None

    # Print before sampling
    print(f"\nApplying {sampler_name}...")
    print(f"Before: {Counter(y_train)}")

    try:
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        print(f"After:  {Counter(y_resampled)}")
        return X_resampled, y_resampled, sampler

    except Exception as e:
        print(f"Error applying {sampler_name}: {str(e)}")
        print("Falling back to No Sampling")
        return X_train, y_train, None


def compare_sampling_distributions(y_train_dict):
    """
    Compare class distributions across different sampling methods

    Parameters:
    -----------
    y_train_dict : dict
        Dictionary mapping sampler names to resampled labels

    Returns:
    --------
    pd.DataFrame : Comparison DataFrame
    """
    import pandas as pd

    comparison_data = []
    for sampler_name, y_train in y_train_dict.items():
        counter = Counter(y_train)
        comparison_data.append({
            'Sampler': sampler_name,
            'Total Samples': len(y_train),
            'Class 0': counter.get(0, 0),
            'Class 1': counter.get(1, 0),
            'Imbalance Ratio': max(counter.values()) / min(counter.values()) if len(counter) > 1 else 1.0
        })

    df = pd.DataFrame(comparison_data)
    return df


if __name__ == "__main__":
    print("Sampling module loaded successfully!")
    print(f"\nUMAP available: {UMAP_AVAILABLE}")
    print("\nAvailable sampling methods:")
    for name in get_all_samplers().keys():
        print(f"  - {name}")
