# Eksperimen SML - Credit Scoring Dataset

Repositori ini berisi rangkaian eksperimen preprocessing data untuk dataset _Default Credit Card Clients_ menggunakan pendekatan standar industri sebelum masuk ke tahap _Machine Learning Modeling_.

## Struktur Repositori

- `.github/workflows/`: Berisi GitHub Actions untuk otomatisasi pengujian pipeline data.
- `credit_scoring_raw/`: Berisi dataset mentah asli (_dirty data_).
- `preprocessing/`: Berisi Jupyter Notebook untuk proses EDA, penanganan duplikat, imputasi _missing value_, dan skrip otomatisasi `.py`.

## Cara Menjalankan Otomatisasi Preprocessing

1. Install seluruh dependensi:
   ```bash
   pip install -r requirements.txt
   ```
