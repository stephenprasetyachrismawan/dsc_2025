# Comprehensive Parkinson's Disease Classification Notebook

## 📋 Deskripsi

Notebook `comprehensive_parkinsons_main.ipynb` adalah notebook penelitian data science lengkap untuk klasifikasi Parkinson's Disease yang mengimplementasikan workflow data science profesional dengan 52 cells dan 39+ konfigurasi eksperimental.

## 🎯 Fitur Utama

### 1. **Workflow Data Science Lengkap**
- ✅ Setup & Import Libraries
- ✅ Data Loading & Inspection
- ✅ Exploratory Data Analysis (EDA)
- ✅ Data Preparation dengan Stratifikasi
- ✅ 5 Scenario Eksperimental
- ✅ Comprehensive Comparison
- ✅ Best Model Selection
- ✅ Model Saving dengan Metadata

### 2. **5 Scenario Eksperimental**

#### **Scenario 1: Preprocessing Methods (6 konfigurasi)**
Membandingkan metode preprocessing:
- StandardScaler
- MinMaxScaler
- RobustScaler
- Normalizer
- QuantileTransformer
- PowerTransformer

#### **Scenario 2: Imbalance Handling (10 konfigurasi)**
Membandingkan teknik sampling:
- None (baseline)
- RandomOverSampler
- RandomUnderSampler
- SMOTE
- ADASYN
- BorderlineSMOTE
- SVMSMOTE
- SMOTETomek
- SMOTEENN
- TomekLinks

#### **Scenario 3: Baseline Models (12 konfigurasi)**
Evaluasi algoritma baseline:
- Logistic Regression
- Decision Tree
- Random Forest
- SVM (Linear & RBF)
- K-Nearest Neighbors
- Naive Bayes
- AdaBoost
- Gradient Boosting
- Extra Trees
- MLP Neural Network
- LightGBM

#### **Scenario 4: Robust Models (6 konfigurasi)**
Testing model robust/advanced:
- XGBoost (tuned)
- LightGBM (tuned)
- CatBoost
- Random Forest (tuned)
- Extra Trees (tuned)
- Gradient Boosting (tuned)

#### **Scenario 5: Ensemble Methods (5 konfigurasi)**
Evaluasi metode ensemble:
- Voting Classifier (Soft)
- Voting Classifier (Hard)
- Stacking Classifier
- Bagging Classifier
- AdaBoost Classifier

### 3. **Evaluasi Komprehensif**
- Multiple metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Visualisasi profesional: bar charts, heatmaps, confusion matrix, ROC curve, PR curve
- Statistical summary across all scenarios
- Best configuration identification

### 4. **Model Deployment Ready**
- Model disimpan dalam format `.pkl` dengan preprocessing pipeline lengkap
- Metadata lengkap dalam format JSON
- Siap untuk production deployment

## 📁 Struktur Notebook (52 Cells)

```
comprehensive_parkinsons_main.ipynb
│
├── Title & Introduction (1 cell)
│
├── 1. Setup & Data Loading (3 cells)
│   ├── Import Libraries
│   ├── Load Data
│   └── Data Inspection
│
├── 2. Exploratory Data Analysis (6 cells)
│   ├── Class Distribution
│   ├── Feature Distributions
│   └── Correlation Analysis
│
├── 3. Data Preparation (1 cell)
│   └── Train-Test Split with Stratification
│
├── 4. Experimental Scenarios Header (1 cell)
│
├── 5. Scenario 1: Preprocessing (3 cells)
│   ├── Testing 6 Methods
│   ├── Results & Comparison
│   └── Visualization
│
├── 6. Scenario 2: Sampling (3 cells)
│   ├── Testing 10 Methods
│   ├── Results & Comparison
│   └── Visualization
│
├── 7. Scenario 3: Baseline Models (3 cells)
│   ├── Testing 12 Models
│   ├── Results & Comparison
│   └── Visualization
│
├── 8. Scenario 4: Robust Models (3 cells)
│   ├── Testing 6 Models
│   ├── Results & Comparison
│   └── Visualization
│
├── 9. Scenario 5: Ensemble Methods (3 cells)
│   ├── Testing 5 Methods
│   ├── Results & Comparison
│   └── Visualization
│
├── 10. Comprehensive Comparison (4 cells)
│   ├── Aggregate All Results
│   ├── Comprehensive Visualization
│   └── Statistical Summary
│
├── 11. Best Model Selection (5 cells)
│   ├── Train Best Pipeline
│   ├── Detailed Evaluation
│   ├── Visualization
│   └── Model Saving
│
└── 12. Conclusion & Recommendations (2 cells)
```

## 🚀 Cara Menggunakan

### Prerequisites

Pastikan modules berikut sudah tersedia:
```
scenario/modules/
├── preprocessing.py
├── sampling.py
├── models.py
├── evaluation.py
├── visualization.py
└── utils.py
```

### Langkah-langkah

1. **Aktifkan Virtual Environment**
   ```bash
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan Jupyter Lab/Notebook**
   ```bash
   jupyter lab
   # atau
   jupyter notebook
   ```

4. **Buka Notebook**
   - Buka file `comprehensive_parkinsons_main.ipynb`

5. **Run All Cells**
   - Pilih menu: `Run > Run All Cells`
   - Atau jalankan cell by cell untuk melihat output secara bertahap

### Expected Runtime

Tergantung pada spesifikasi hardware:
- **Fast Machine** (16GB RAM, Modern CPU): ~10-15 menit
- **Standard Machine** (8GB RAM): ~20-30 menit
- **Slower Machine** (4GB RAM): ~30-45 menit

## 📊 Output yang Dihasilkan

### 1. **Hasil CSV**
```
results/
├── scenario1_preprocessing/
│   └── comparison.csv
├── scenario2_sampling/
│   └── comparison.csv
├── scenario3_baseline/
│   └── comparison.csv
├── scenario4_robust/
│   └── comparison.csv
├── scenario5_ensemble/
│   └── comparison.csv
└── comparison/
    └── comprehensive_results.csv
```

### 2. **Visualisasi PNG**
```
results/
├── comparison/
│   ├── class_distribution.png
│   ├── feature_distributions.png
│   ├── correlation_matrix.png
│   ├── comprehensive_comparison.png
│   └── best_model_evaluation.png
├── scenario1_preprocessing/
│   └── comparison_plot.png
├── scenario2_sampling/
│   └── comparison_plot.png
├── scenario3_baseline/
│   └── comparison_plot.png
├── scenario4_robust/
│   └── comparison_plot.png
└── scenario5_ensemble/
    └── comparison_plot.png
```

### 3. **Model Files**
```
models/
├── best_parkinsons_model.pkl       # Model + Preprocessor + Metadata
└── best_model_metadata.json        # Metadata lengkap
```

## 🔧 Troubleshooting

### Error: Module not found

**Problem**: `ModuleNotFoundError: No module named 'src'` atau `'scenario'`

**Solution**:
```bash
# Pastikan menjalankan dari root directory project
cd /path/to/romantic-chatelet

# Atau tambahkan ke PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/romantic-chatelet/scenario"
```

### Error: Data file not found

**Problem**: `FileNotFoundError: data/parkinsons/parkinsons.data`

**Solution**:
```bash
# Pastikan file data ada di lokasi yang benar
ls data/parkinsons/parkinsons.data

# Atau sesuaikan path di notebook cell Data Loading
```

### Error: Memory Error

**Problem**: `MemoryError` saat training model besar

**Solution**:
- Kurangi jumlah iterasi pada model tertentu
- Skip beberapa model yang resource-intensive
- Jalankan scenario secara terpisah

### Error: Unicode Encoding (Windows)

**Problem**: `UnicodeEncodeError` pada console output

**Solution**:
- Ini hanya mempengaruhi print output, tidak mempengaruhi hasil
- File tetap terbentuk dengan benar
- Atau tambahkan di awal cell:
```python
import sys
sys.stdout.reconfigure(encoding='utf-8')
```

## 📈 Interpretasi Hasil

### Metrics yang Digunakan

1. **Accuracy**: Overall correctness
2. **Precision**: Positive predictive value (PPV)
3. **Recall**: Sensitivity / True positive rate
4. **F1-Score**: Harmonic mean of precision and recall
5. **ROC-AUC**: Area under ROC curve

### Memilih Model Terbaik

Untuk medical diagnosis (Parkinson's):
- **Prioritas Recall**: Minimize false negatives (missed diagnoses)
- **Balance F1-Score**: Overall balance between precision and recall
- **High ROC-AUC**: Good discrimination ability

### Rekomendasi

Pilih model berdasarkan:
1. **F1-Score tertinggi** untuk balance terbaik
2. **Recall tinggi** jika prioritas detect semua pasien
3. **Precision tinggi** jika prioritas menghindari false alarms

## 📝 Catatan Penting

1. **Random State**: Semua proses menggunakan `random_state=42` untuk reproducibility
2. **Stratification**: Train-test split menggunakan stratifikasi untuk menjaga proporsi kelas
3. **Pipeline**: Best model disimpan dengan preprocessing pipeline lengkap
4. **Metadata**: Semua konfigurasi dan metrics tersimpan untuk traceability

## 🎓 Best Practices

1. **Jalankan dari awal**: Selalu run all cells dari awal untuk konsistensi
2. **Check results**: Verifikasi hasil di folder `results/`
3. **Backup models**: Simpan file `.pkl` yang dihasilkan
4. **Documentation**: Catat insights dari setiap scenario
5. **Iterasi**: Gunakan hasil untuk iterasi dan improvement

## 📚 Referensi

Notebook ini mengikuti best practices dari:
- Scikit-learn documentation
- Imbalanced-learn library
- Machine Learning best practices
- Medical AI/ML guidelines

## 🤝 Support

Jika ada pertanyaan atau issues:
1. Check troubleshooting section
2. Review module documentation di `scenario/modules/README.md`
3. Check CHANGELOG.md untuk updates

## ✅ Checklist Eksekusi

- [ ] Virtual environment aktif
- [ ] Dependencies terinstall
- [ ] Data tersedia di `data/parkinsons/`
- [ ] Modules tersedia di `scenario/modules/`
- [ ] Jupyter Lab/Notebook running
- [ ] Notebook dibuka
- [ ] Run All Cells berhasil
- [ ] Results tersimpan di `results/`
- [ ] Model tersimpan di `models/`
- [ ] Review visualisasi dan metrics
- [ ] Dokumentasikan findings

---

**Status**: ✅ Ready to Execute  
**Version**: 1.0  
**Last Updated**: 2025  
**Total Cells**: 52  
**Total Configurations**: 39+

