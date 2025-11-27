"""
LoRAS-UMAP Implementation
Localized Random Affine Shadowsampling with UMAP

Modul ini berisi implementasi algoritma LoRAS-UMAP untuk menangani 
imbalanced dataset dengan memanfaatkan UMAP embedding.
"""

import numpy as np
import umap
from sklearn.neighbors import NearestNeighbors
from collections import Counter


class LoRASUMAP:
    """
    LoRAS-UMAP: Localized Random Affine Shadowsampling with UMAP
    
    Algoritma:
    1. UMAP Embedding: Proyeksi data ke low-dimensional space
    2. Local Region Identification: Cari k-nearest neighbors untuk setiap minority sample
    3. Adaptive Shadowsampling: Generate synthetic samples dengan interpolasi + noise
    
    Parameters
    ----------
    n_neighbors : int, default=15
        Jumlah neighbors untuk UMAP embedding
    
    min_dist : float, default=0.1
        Parameter UMAP untuk minimum distance
    
    n_components : int, default=2
        Dimensi target untuk UMAP embedding
    
    sampling_strategy : str or float, default='auto'
        Strategi sampling untuk minority class
        - 'auto': Balance dataset (ratio 1:1)
        - float: Desired ratio of minority/majority
    
    k_neighbors : int, default=5
        Jumlah neighbors untuk shadowsampling
    
    random_state : int, default=42
        Random seed untuk reproducibility
    
    noise_scale : float, default=0.01
        Skala noise yang ditambahkan ke synthetic samples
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
        
        # Initialize UMAP
        self.umap_model = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=n_components,
            random_state=random_state
        )
        
        # Storage for fitted data
        self.X_embedded_ = None
        self.minority_class_ = None
        
    def _calculate_n_synthetic(self, y):
        """Hitung jumlah synthetic samples yang perlu dibuat"""
        class_counts = Counter(y)
        self.minority_class_ = min(class_counts, key=class_counts.get)
        majority_count = max(class_counts.values())
        minority_count = class_counts[self.minority_class_]
        
        if self.sampling_strategy == 'auto':
            # Balance dataset completely
            n_synthetic = majority_count - minority_count
        elif isinstance(self.sampling_strategy, float):
            # Target specific ratio
            n_synthetic = int(majority_count * self.sampling_strategy) - minority_count
        else:
            raise ValueError("sampling_strategy must be 'auto' or float")
        
        return max(0, n_synthetic)
    
    def fit_resample(self, X, y):
        """
        Fit LoRAS-UMAP dan resample data
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        
        y : array-like of shape (n_samples,)
            Target values
        
        Returns
        -------
        X_resampled : array of shape (n_samples_new, n_features)
            Resampled training data
        
        y_resampled : array of shape (n_samples_new,)
            Resampled target values
        """
        np.random.seed(self.random_state)
        
        # Calculate jumlah synthetic samples
        n_synthetic = self._calculate_n_synthetic(y)
        
        if n_synthetic == 0:
            print("Dataset sudah balanced, tidak perlu oversampling")
            return X, y
        
        # Step 1: UMAP Embedding
        print(f"Step 1: UMAP Embedding ke {self.n_components}D...")
        X_embedded = self.umap_model.fit_transform(X)
        self.X_embedded_ = X_embedded
        
        # Separate minority dan majority class
        minority_mask = y == self.minority_class_
        X_minority = X[minority_mask]
        X_minority_embedded = X_embedded[minority_mask]
        
        print(f"Minority class samples: {len(X_minority)}")
        print(f"Synthetic samples to generate: {n_synthetic}")
        
        # Step 2: Local Region Identification
        print(f"Step 2: Identifying local regions (k={self.k_neighbors})...")
        nn_model = NearestNeighbors(n_neighbors=self.k_neighbors + 1)
        nn_model.fit(X_minority_embedded)
        distances, indices = nn_model.kneighbors(X_minority_embedded)
        
        # Step 3: Adaptive Shadowsampling
        print("Step 3: Generating synthetic samples...")
        synthetic_samples = []
        
        for i in range(n_synthetic):
            # Pilih random minority sample
            idx = np.random.randint(0, len(X_minority))
            sample = X_minority[idx]
            
            # Pilih random neighbor (exclude self at index 0)
            neighbor_idx_relative = np.random.choice(indices[idx][1:])
            neighbor = X_minority[neighbor_idx_relative]
            
            # Generate synthetic sample (linear interpolation + noise)
            alpha = np.random.random()
            synthetic = sample + alpha * (neighbor - sample)
            
            # Add small random noise
            noise = np.random.normal(0, self.noise_scale, size=synthetic.shape)
            synthetic = synthetic + noise
            
            synthetic_samples.append(synthetic)
        
        # Combine original + synthetic
        X_synthetic = np.array(synthetic_samples)
        y_synthetic = np.full(n_synthetic, self.minority_class_)
        
        X_resampled = np.vstack([X, X_synthetic])
        y_resampled = np.concatenate([y, y_synthetic])
        
        print(f"✓ Resampling complete!")
        print(f"  Original shape: {X.shape}, New shape: {X_resampled.shape}")
        print(f"  Class distribution: {Counter(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def get_embedded_data(self):
        """Return embedded data hasil UMAP transform"""
        if self.X_embedded_ is None:
            raise ValueError("Must call fit_resample first")
        return self.X_embedded_

