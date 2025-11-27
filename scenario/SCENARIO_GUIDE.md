# Scenario Guide - DSC Project

Panduan lengkap untuk semua scenario eksperimen.

## 📚 Overview

Project ini berisi multiple scenario untuk Parkinson's Disease classification dengan berbagai pendekatan machine learning dan oversampling techniques.

## 🎯 Scenario 1: LoRAS-UMAP Baseline

**Status**: ✅ Complete

**Lokasi**: `scenario/scenario1/`

**Deskripsi**: Implementasi algoritma LoRAS-UMAP (Localized Random Affine Shadowsampling with UMAP) untuk menangani imbalanced dataset.

**Key Features**:
- UMAP embedding untuk dimensionality reduction
- Local region identification dengan k-NN
- Adaptive shadowsampling
- Comparison dengan No Sampling dan SMOTE
- Evaluation dengan 5 classifiers
- Statistical validation

**Files**:
- `scenario1_loras_umap_baseline.ipynb` - Notebook utama
- `loras_umap_implementation.py` - Implementasi LoRAS-UMAP
- `utils.py` - Utility functions
- `README.md` - Dokumentasi lengkap

**How to Run**:
```bash
cd scenario/scenario1
jupyter notebook scenario1_loras_umap_baseline.ipynb
# Cell → Run All
```

**Expected Output**:
- Comprehensive results CSV
- UMAP embedding visualizations
- Performance comparison charts
- Statistical test results

---

## 📋 Planned Scenarios

### Scenario 2: Feature Engineering & Hyperparameter Tuning
**Status**: 🔜 Planned

**Objectives**:
- Advanced feature engineering
- Grid/Random search hyperparameter tuning
- Feature selection techniques
- Model optimization

### Scenario 3: Ensemble Methods
**Status**: 🔜 Planned

**Objectives**:
- Voting classifier
- Stacking ensemble
- Blending techniques
- Weighted ensemble

### Scenario 4: Deep Learning Approaches
**Status**: 🔜 Planned

**Objectives**:
- Neural network architectures
- Autoencoder for feature learning
- Transfer learning
- Deep ensemble

---

## 🏗️ Struktur Directory

```
scenario/
├── SCENARIO_GUIDE.md          # This file
├── __init__.py                # Package init
│
├── scenario1/                 # LoRAS-UMAP Baseline
│   ├── README.md
│   ├── __init__.py
│   ├── scenario1_loras_umap_baseline.ipynb
│   ├── loras_umap_implementation.py
│   ├── utils.py
│   └── create_notebook.py
│
├── scenario2/                 # Feature Engineering (planned)
│   └── ...
│
├── scenario3/                 # Ensemble Methods (planned)
│   └── ...
│
└── scenario4/                 # Deep Learning (planned)
    └── ...
```

## 🚀 Quick Start

### Setup Environment
```bash
cd /home/steve/priv_proj/dsc
source venv/bin/activate
```

### Run Scenario 1
```bash
cd scenario/scenario1
jupyter notebook scenario1_loras_umap_baseline.ipynb
```

### Check Results
```bash
cd ../../results/scenario1
ls -lh
```

## 📊 Common Workflow

All scenarios follow similar workflow:

1. **Data Loading**: Load Parkinson's dataset
2. **Preprocessing**: Scaling, splitting
3. **Method Application**: Apply oversampling/technique
4. **Model Training**: Train multiple classifiers
5. **Evaluation**: Comprehensive metrics
6. **Visualization**: Charts & plots
7. **Statistical Testing**: Validate results
8. **Save Results**: CSV, JSON, images

## 📈 Results Directory

```
results/
├── scenario1/
│   ├── comprehensive_results.csv
│   ├── average_results.csv
│   ├── best_configuration.json
│   └── *.png (visualizations)
│
├── scenario2/
│   └── ...
│
└── ...
```

## 🔧 Modular Components

### Reusable Modules

Each scenario dapat menggunakan:
- Custom implementations (e.g., LoRAS-UMAP)
- Utility functions untuk evaluation
- Visualization helpers
- Result saving functions

### Adding New Scenario

1. Create directory: `scenario/scenarioN/`
2. Create files:
   - `README.md` - Documentation
   - `__init__.py` - Package init
   - `scenarioN_*.ipynb` - Main notebook
   - `implementation.py` - Core algorithm
   - `utils.py` - Helper functions
3. Update `SCENARIO_GUIDE.md`
4. Update `requirements.txt` if needed

### Template Structure

```python
# scenarioN_template.ipynb structure:
# 1. Setup & Data Loading
# 2. Data Preparation
# 3. Method Implementation
# 4. Comparison Methods
# 5. Visualization
# 6. Classifier Evaluation
# 7. Results Analysis
# 8. Performance Visualizations
# 9. Statistical Testing
# 10. Save Results
# 11. Final Summary
```

## 📝 Best Practices

1. **Reproducibility**: Always use `random_state=42`
2. **Documentation**: Comment code dalam Bahasa Indonesia
3. **Modularity**: Separate implementation dari notebook
4. **Visualization**: Save all plots as PNG/PDF
5. **Results**: Save comprehensive results as CSV/JSON
6. **Testing**: Include statistical validation
7. **README**: Update documentation

## 🔍 Comparison Matrix

| Scenario | Method | Complexity | Performance | Interpretability |
|----------|--------|------------|-------------|------------------|
| 1. LoRAS-UMAP | UMAP + Shadowsampling | Medium | High | High |
| 2. Feature Eng | Feature Selection | Low | Medium-High | High |
| 3. Ensemble | Multiple Models | High | Very High | Medium |
| 4. Deep Learning | Neural Networks | Very High | High | Low |

## 📚 Dependencies

### Core
- numpy, pandas, matplotlib, seaborn
- scikit-learn, scipy

### Scenario-Specific
- **Scenario 1**: umap-learn, xgboost, imbalanced-learn
- **Scenario 2**: optuna, feature-engine
- **Scenario 3**: mlxtend
- **Scenario 4**: tensorflow/pytorch

## 🎓 Learning Path

Recommended order untuk pemahaman:

1. **Scenario 1**: Understand oversampling & UMAP
2. **Scenario 2**: Learn feature engineering
3. **Scenario 3**: Master ensemble techniques
4. **Scenario 4**: Explore deep learning

## 💡 Tips & Tricks

### Performance Optimization
- Use `n_jobs=-1` untuk parallel processing
- Cache UMAP embeddings untuk reuse
- Vectorize operations dengan NumPy

### Debugging
- Check data shapes after each step
- Visualize intermediate results
- Use small samples untuk testing

### Visualization
- Use consistent color schemes
- Save plots with high DPI (300)
- Include legends & labels

## 📧 Support

Untuk pertanyaan atau issues:
1. Check README di masing-masing scenario
2. Review notebook comments
3. Examine implementation code

---

**Last Updated**: November 2024  
**Version**: 1.0  
**Status**: Active Development

