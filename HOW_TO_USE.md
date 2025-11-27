# Panduan Penggunaan Notebook EDA Parkinson's Disease

## ✅ Setup Selesai!

Semua yang dibutuhkan sudah terinstall:
- ✅ Virtual environment (venv)
- ✅ Pandoc (untuk konversi notebook)
- ✅ Playwright + Chromium (untuk export PDF)
- ✅ Dependencies Python (pandas, numpy, matplotlib, dll)
- ✅ Notebook EDA lengkap

## 🚀 Cara Menjalankan Notebook

### 1. Aktifkan Virtual Environment

```bash
cd /home/steve/priv_proj/dsc
source venv/bin/activate
```

### 2. Jalankan Jupyter Notebook

```bash
jupyter notebook notebooks/parkinsons_eda.ipynb
```

Atau gunakan Jupyter Lab:

```bash
jupyter lab notebooks/parkinsons_eda.ipynb
```

### 3. Run All Cells

Setelah notebook terbuka di browser:
- Klik menu: **Cell → Run All**
- Atau tekan: **Shift + Enter** untuk menjalankan cell per cell

## 📄 Cara Export ke PDF

Ada beberapa metode untuk export ke PDF:

### Metode 1: Via Jupyter Interface (WebPDF - Direkomendasikan)

Setelah run all cells, di menu Jupyter Notebook:
```
File → Save and Export Notebook As... → WebPDF
```

### Metode 2: Via Command Line (WebPDF)

```bash
cd /home/steve/priv_proj/dsc
source venv/bin/activate
export PATH="$HOME/local/bin:$PATH"

jupyter nbconvert --to webpdf notebooks/parkinsons_eda.ipynb
```

Output: `parkinsons_eda.pdf` akan dibuat di folder `notebooks/`

### Metode 3: Via Command Line (HTML kemudian PDF)

```bash
# 1. Convert ke HTML dulu
jupyter nbconvert --to html notebooks/parkinsons_eda.ipynb

# 2. Buka HTML di browser dan Print to PDF
# Atau gunakan wkhtmltopdf jika terinstall
```

## 📊 Isi Notebook

Notebook berisi analisis lengkap:

1. **Import Libraries** - Setup environment
2. **Load Dataset** - Membaca data parkinsons.data
3. **Identitas Data** - Shape, columns, data types
4. **Statistik Deskriptif** - Mean, median, std, dll
5. **Pemeriksaan Kualitas** - Missing values, duplicates
6. **Analisis Target Variable** - Distribusi status (Sehat vs Parkinson)
7. **Deteksi Outliers** - Metode IQR + visualisasi boxplot
8. **Distribusi Fitur** - Histogram semua fitur
9. **Analisis Korelasi** - Heatmap + korelasi dengan target
10. **Analisis Univariat** - Perbandingan berdasarkan status
11. **Ringkasan** - Kesimpulan karakteristik data

## 🔧 Troubleshooting

### Jika Pandoc Error

Pastikan Pandoc ada di PATH:
```bash
export PATH="$HOME/local/bin:$PATH"
echo 'export PATH="$HOME/local/bin:$PATH"' >> ~/.bashrc
pandoc --version
```

### Jika Export PDF Gagal

Gunakan alternatif:
```bash
# Export ke HTML
jupyter nbconvert --to html notebooks/parkinsons_eda.ipynb

# Buka HTML di browser Chrome/Firefox dan Print to PDF
```

### Jika Ada Error Import

Re-install dependencies:
```bash
source venv/bin/activate
pip install -r requirements.txt
```

## 📝 File-file Penting

```
dsc/
├── venv/                          # Virtual environment
├── data/
│   └── parkinsons/
│       └── parkinsons.data        # Dataset
├── notebooks/
│   └── parkinsons_eda.ipynb       # Notebook EDA
├── requirements.txt               # Dependencies list
├── HOW_TO_USE.md                 # Panduan ini
└── INSTALL_PANDOC.md             # Info instalasi Pandoc
```

## 🎯 Quick Start (All-in-One)

```bash
# 1. Masuk ke directory project
cd /home/steve/priv_proj/dsc

# 2. Aktifkan venv
source venv/bin/activate

# 3. Tambahkan pandoc ke PATH
export PATH="$HOME/local/bin:$PATH"

# 4. Jalankan Jupyter
jupyter notebook notebooks/parkinsons_eda.ipynb

# 5. Di Jupyter: Cell → Run All
# 6. Untuk export: File → Save and Export Notebook As → WebPDF
```

Selamat menganalisis data! 🎉

