#!/bin/bash
# Script untuk test export notebook ke PDF

cd /home/steve/priv_proj/dsc
source venv/bin/activate
export PATH="$HOME/local/bin:$PATH"

echo "==========================================="
echo "TEST EXPORT NOTEBOOK KE PDF"
echo "==========================================="
echo ""

echo "1. Checking Pandoc..."
pandoc --version | head -1

echo ""
echo "2. Checking Jupyter nbconvert..."
jupyter nbconvert --version

echo ""
echo "3. Available export formats:"
jupyter nbconvert --help | grep "^\s*--to" | head -10

echo ""
echo "==========================================="
echo "READY TO EXPORT!"
echo "==========================================="
echo ""
echo "Untuk export ke PDF, gunakan salah satu:"
echo ""
echo "# Via WebPDF (Direkomendasikan):"
echo "jupyter nbconvert --to webpdf notebooks/parkinsons_eda.ipynb"
echo ""
echo "# Via HTML (Alternatif):"
echo "jupyter nbconvert --to html notebooks/parkinsons_eda.ipynb"
echo ""
echo "Atau gunakan Jupyter UI: File → Save and Export Notebook As → WebPDF"

