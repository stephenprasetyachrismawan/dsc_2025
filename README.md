# Proyek Data Science - Parkinson's Disease Analysis

Proyek komprehensif untuk analisis dan klasifikasi Parkinson's Disease menggunakan berbagai teknik machine learning, termasuk EDA, oversampling methods, dan advanced algorithms.

## 📁 Struktur Proyek

```
dsc/
├── venv/                          # Virtual environment Python
├── data/
│   └── parkinsons/
│       └── parkinsons.data        # Dataset Parkinson's Disease (195 rows, 24 cols)
├── notebooks/
│   └── parkinsons_eda.ipynb       # Notebook EDA lengkap
├── scenario/                      # Experimental scenarios
│   ├── SCENARIO_GUIDE.md         # Panduan semua scenario
│   ├── __init__.py
│   └── scenario1/                # LoRAS-UMAP Baseline
│       ├── README.md
│       ├── scenario1_loras_umap_baseline.ipynb
│       ├── loras_umap_implementation.py
│       ├── utils.py
│       └── __init__.py
├── results/                       # Output eksperimen
│   └── scenario1/                # Results Scenario 1
├── requirements.txt               # Dependencies Python
├── HOW_TO_USE.md                  # Panduan lengkap penggunaan
├── INSTALL_PANDOC.md              # Info instalasi Pandoc
├── test_export.sh                 # Script test export functionality
└── README.md                      # File ini
```

## ✅ Setup Lengkap

Proyek ini sudah dilengkapi dengan:

1. **Virtual Environment** - Environment Python terisolasi
2. **Pandoc 3.1.11** - Terinstall di `~/local/bin/pandoc`
3. **Playwright + Chromium** - Untuk export WebPDF
4. **Dependencies Python**:
   - pandas, numpy (data manipulation)
   - matplotlib, seaborn (visualisasi)
   - jupyter, ipykernel (notebook environment)
   - scikit-learn, scipy (machine learning & statistics)
   - umap-learn, xgboost (advanced algorithms)
   - imbalanced-learn (oversampling techniques)
   - playwright, nbconvert (export PDF)

## 🚀 Quick Start

```bash
# 1. Masuk ke directory
cd /home/steve/priv_proj/dsc

# 2. Aktifkan virtual environment
source venv/bin/activate

# 3. Tambahkan Pandoc ke PATH
export PATH="$HOME/local/bin:$PATH"

# 4. Jalankan Jupyter Notebook
jupyter notebook notebooks/parkinsons_eda.ipynb
```

Setelah notebook terbuka di browser, klik: **Cell → Run All**

## 📄 Export ke PDF

### Cara 1: Via Jupyter Interface (Termudah)

Di Jupyter Notebook yang sudah di-run:
```
File → Save and Export Notebook As... → WebPDF
```

### Cara 2: Via Command Line

```bash
cd /home/steve/priv_proj/dsc
source venv/bin/activate
export PATH="$HOME/local/bin:$PATH"

jupyter nbconvert --to webpdf notebooks/parkinsons_eda.ipynb
```

Output: `parkinsons_eda.pdf` akan dibuat di folder `notebooks/`

### Cara 3: Export ke HTML (Alternatif)

```bash
jupyter nbconvert --to html notebooks/parkinsons_eda.ipynb
# Kemudian buka HTML di browser dan Print to PDF
```

## 📊 Isi Notebook EDA

Notebook berisi analisis lengkap dengan 11 bagian:

1. **Import Libraries** - Setup environment & konfigurasi
2. **Load Dataset** - Membaca data parkinsons.data  
3. **Identitas Data** - Dimensi, kolom, tipe data, memory usage
4. **Statistik Deskriptif** - Mean, median, std, skewness, kurtosis
5. **Pemeriksaan Kualitas Data** - Missing values, duplikat
6. **Analisis Target Variable** - Distribusi status (Sehat vs Parkinson)
7. **Deteksi Outliers** - Metode IQR + visualisasi boxplot
8. **Distribusi Fitur** - Histogram semua fitur numerik
9. **Analisis Korelasi** - Heatmap + korelasi dengan target
10. **Analisis Univariat** - Perbandingan berdasarkan status
11. **Ringkasan Karakteristik** - Kesimpulan lengkap

### Visualisasi yang Dihasilkan:

- Bar chart & pie chart distribusi target
- Boxplot untuk deteksi outliers (20+ fitur)
- Histogram distribusi semua fitur
- Heatmap correlation matrix
- Bar chart korelasi fitur dengan target
- Histogram perbandingan distribusi berdasarkan status

## 📈 Informasi Dataset

- **Sumber**: Parkinson's Disease Dataset (UCI ML Repository)
- **Jumlah observasi**: 195 baris (147 Parkinson, 48 Healthy)
- **Jumlah fitur**: 22 acoustic features + 1 identifier + 1 target
- **Target variable**: `status` (0 = Sehat, 1 = Parkinson)
- **Imbalance Ratio**: 3.06:1
- **Fitur**: Pengukuran akustik suara (MDVP:Fo, Jitter, Shimmer, HNR, dll)

## 🎯 Experimental Scenarios

### ✅ Scenario 1: LoRAS-UMAP Baseline (COMPLETE)

**Lokasi**: `scenario/scenario1/`

**Deskripsi**: Implementasi algoritma LoRAS-UMAP (Localized Random Affine Shadowsampling with UMAP) untuk menangani imbalanced dataset.

**Key Features**:
- UMAP embedding untuk dimensionality reduction
- Adaptive shadowsampling dengan k-nearest neighbors
- Comparison dengan No Sampling dan SMOTE
- Evaluation dengan 5 classifiers (LR, RF, XGBoost, SVM, GBM)
- Comprehensive metrics: F1, Balanced Acc, AUPRC, ROC-AUC, MCC
- Statistical validation dengan paired t-test

**Cara Menjalankan**:
```bash
cd scenario/scenario1
jupyter notebook scenario1_loras_umap_baseline.ipynb
# Cell → Run All
```

**Output**: Results tersimpan di `results/scenario1/`

### 🔜 Scenario 2-4 (Planned)
- **Scenario 2**: Feature Engineering & Hyperparameter Tuning
- **Scenario 3**: Ensemble Methods
- **Scenario 4**: Deep Learning Approaches

Lihat `scenario/SCENARIO_GUIDE.md` untuk detail lengkap.

## 🔧 Dependencies

Lihat `requirements.txt` untuk daftar lengkap. Utama:

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
jupyter>=1.0.0
scikit-learn>=1.3.0
scipy>=1.10.0
```

## 📚 Dokumentasi Tambahan

- **HOW_TO_USE.md** - Panduan lengkap penggunaan notebook
- **INSTALL_PANDOC.md** - Info instalasi Pandoc
- **test_export.sh** - Script untuk test kemampuan export

## 🐛 Troubleshooting

### Pandoc tidak ditemukan

```bash
export PATH="$HOME/local/bin:$PATH"
echo 'export PATH="$HOME/local/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
pandoc --version
```

### Export PDF gagal

Coba export ke HTML dulu:
```bash
jupyter nbconvert --to html notebooks/parkinsons_eda.ipynb
```

Kemudian buka HTML di browser dan Print to PDF.

### Error saat run notebook

Re-install dependencies:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

## 👤 Penggunaan

Proyek ini dibuat untuk analisis karakteristik data Parkinson's Disease secara komprehensif dengan dukungan export ke format PDF untuk dokumentasi dan presentasi.

---

**Status**: ✅ Siap digunakan  
**Pandoc**: ✅ Terinstall (v3.1.11)  
**Export PDF**: ✅ Supported (WebPDF via Playwright)  
**Last Updated**: November 2024

