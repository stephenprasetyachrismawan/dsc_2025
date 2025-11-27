# Instalasi Pandoc untuk Jupyter Notebook

Error yang muncul karena Pandoc belum terinstall di sistem. Berikut cara mengatasinya:

## Opsi 1: Install Pandoc (Memerlukan sudo)

```bash
sudo apt update
sudo apt install -y pandoc
```

## Opsi 2: Install via Conda (Jika menggunakan Conda/Miniconda)

```bash
conda install -c conda-forge pandoc
```

## Opsi 3: Download Binary Langsung

1. Kunjungi: https://github.com/jgm/pandoc/releases
2. Download versi terbaru untuk Linux
3. Extract dan install manual

## Opsi 4: Jalankan Notebook Tanpa Export

Jika tidak perlu export ke PDF/HTML, cukup jalankan notebook biasa:

```bash
cd /home/steve/priv_proj/dsc
source venv/bin/activate
jupyter notebook notebooks/parkinsons_eda.ipynb
```

Atau gunakan Jupyter Lab:

```bash
jupyter lab notebooks/parkinsons_eda.ipynb
```

## Verifikasi Pandoc Terinstall

```bash
pandoc --version
```

Jika berhasil, akan muncul informasi versi Pandoc.

