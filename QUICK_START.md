# 🚀 Quick Start Guide - Comprehensive Parkinson's Notebook

## File Utama
📓 **`comprehensive_parkinsons_main.ipynb`** - Notebook penelitian lengkap (52 cells, 39+ konfigurasi)

## ⚡ Quick Start (3 Langkah)

### 1️⃣ Aktifkan Environment
```bash
venv\Scripts\activate
```

### 2️⃣ Jalankan Jupyter
```bash
jupyter lab
# atau
jupyter notebook
```

### 3️⃣ Run All Cells
- Buka `comprehensive_parkinsons_main.ipynb`
- Menu: `Run > Run All Cells`
- Tunggu ~15-30 menit (tergantung hardware)

## 📊 Yang Dihasilkan

### ✅ Results (CSV)
```
results/
├── scenario1_preprocessing/comparison.csv    # 6 metode
├── scenario2_sampling/comparison.csv         # 10 metode
├── scenario3_baseline/comparison.csv         # 12 model
├── scenario4_robust/comparison.csv           # 6 model
├── scenario5_ensemble/comparison.csv         # 5 model
└── comparison/comprehensive_results.csv      # Semua (39+)
```

### 📈 Visualizations (PNG)
```
results/
├── comparison/
│   ├── class_distribution.png
│   ├── feature_distributions.png
│   ├── correlation_matrix.png
│   ├── comprehensive_comparison.png
│   └── best_model_evaluation.png
└── scenario[1-5]_*/comparison_plot.png
```

### 🤖 Model Files
```
models/
├── best_parkinsons_model.pkl        # Model + Pipeline
└── best_model_metadata.json         # Metadata
```

## 📋 Struktur Notebook

| Section | Cells | Deskripsi |
|---------|-------|-----------|
| **Title & Intro** | 1 | Pengenalan penelitian |
| **Setup** | 3 | Import & load data |
| **EDA** | 6 | Analisis eksplorasi data |
| **Scenario 1** | 3 | Preprocessing (6 metode) |
| **Scenario 2** | 3 | Sampling (10 metode) |
| **Scenario 3** | 3 | Baseline Models (12 model) |
| **Scenario 4** | 3 | Robust Models (6 model) |
| **Scenario 5** | 3 | Ensemble (5 metode) |
| **Comparison** | 4 | Analisis komparatif semua |
| **Best Model** | 5 | Training & saving terbaik |
| **Conclusion** | 2 | Kesimpulan & rekomendasi |
| **TOTAL** | **52** | **39+ konfigurasi** |

## 🎯 Key Features

✅ **5 Scenario Eksperimental** - Preprocessing, Sampling, Baseline, Robust, Ensemble  
✅ **39+ Konfigurasi** - Testing komprehensif  
✅ **Multiple Metrics** - Accuracy, Precision, Recall, F1, ROC-AUC  
✅ **Rich Visualizations** - Heatmaps, bar charts, confusion matrix, ROC, PR curves  
✅ **Reproducible** - Random state = 42 di semua proses  
✅ **Production Ready** - Model + pipeline siap deploy  

## 🔧 Modules yang Digunakan

Notebook ini menggunakan modules dari folder `scenario/modules/`:
- `preprocessing.py` - 6 metode scaling
- `sampling.py` - 10 teknik imbalance handling  
- `models.py` - 23 machine learning models
- `evaluation.py` - Metrics & evaluation functions
- `visualization.py` - Plotting functions
- `utils.py` - Helper functions

## ⏱️ Expected Runtime

| Hardware | Runtime |
|----------|---------|
| Fast (16GB RAM) | ~10-15 menit |
| Standard (8GB) | ~20-30 menit |
| Slower (4GB) | ~30-45 menit |

## ❗ Troubleshooting

**Module not found?**
```bash
cd /path/to/romantic-chatelet
export PYTHONPATH="${PYTHONPATH}:$(pwd)/scenario"
```

**Data not found?**
```bash
# Check file exists
ls data/parkinsons/parkinsons.data
```

**Memory error?**
- Skip heavy models atau jalankan scenario terpisah

## 📚 Dokumentasi Lengkap

Lihat **`README_NOTEBOOK.md`** untuk dokumentasi detail termasuk:
- Penjelasan setiap scenario
- Interpretasi hasil
- Best practices
- Troubleshooting lengkap

## 🎓 Usage Example

Setelah notebook selesai, gunakan model:

```python
import pickle

# Load model package
with open('models/best_parkinsons_model.pkl', 'rb') as f:
    package = pickle.load(f)

preprocessor = package['preprocessor']
model = package['model']
metadata = package['metadata']

# Predict new data
X_new_preprocessed = preprocessor.transform(X_new)
predictions = model.predict(X_new_preprocessed)
probabilities = model.predict_proba(X_new_preprocessed)
```

## ✨ Highlights

🏆 **Best Configuration** - Otomatis dipilih berdasarkan F1-Score  
📊 **Comprehensive Comparison** - Side-by-side semua konfigurasi  
🔬 **Scientific Rigor** - Stratified split, proper validation  
💾 **Complete Package** - Model + preprocessor + metadata  
📈 **Professional Viz** - Publication-ready visualizations  

---

**Status**: ✅ Ready to Execute  
**File**: `comprehensive_parkinsons_main.ipynb`  
**Cells**: 52  
**Configurations**: 39+  
**Estimated Time**: 15-30 minutes  

**Happy Analyzing! 🚀📊🤖**

