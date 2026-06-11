import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

def run_preprocessing():
    print("=== Memulai Otomatisasi Preprocessing ===")
    
    # 1. Load Data Mentah
    raw_data_path = "credit_scoring_raw/credit_scoring_raw.csv"
    if not os.path.exists(raw_data_path):
        raise FileNotFoundError(f"Data mentah tidak ditemukan di {raw_data_path}")
        
    df = pd.read_csv(raw_data_path)
    df_preprocessed = df.copy()
    
    # 2. Membersihkan Nama Kolom
    df_preprocessed.columns = (
        df_preprocessed.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    
    # 3. Menentukan & Mengubah Nama Kolom Target secara Manual
    target_col = "default.payment.next.month"
    if target_col in df_preprocessed.columns:
        df_preprocessed = df_preprocessed.rename(columns={target_col: "target"})
    
    # 4. Menghapus Duplikat Awal
    df_preprocessed = df_preprocessed.drop_duplicates()
    
    # 5. Menangani Missing Value (Imputasi Median)
    numeric_cols = df_preprocessed.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df_preprocessed[col] = df_preprocessed[col].fillna(df_preprocessed[col].median())
        
    # 6. Menghapus Kolom ID dan Standarisasi Fitur
    X = df_preprocessed.drop(columns=["id", "target"])
    y = df_preprocessed["target"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Gabungkan kembali fitur dengan target
    df_final = pd.concat([X_scaled_df, y.reset_index(drop=True)], axis=1)
    
    # 7. Menghapus Duplikat Akhir yang muncul setelah ID dibuang
    df_final = df_final.drop_duplicates()
    
    # 8. Menyimpan Hasil Cleaned Data
    output_dir = "preprocessing/credit_scoring_preprocessing"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "credit_scoring_preprocessed.csv")
    df_final.to_csv(output_path, index=False)
    
    print(f"=== Preprocessing Sukses! Data disimpan di: {output_path} ===")
    print(f"Shape Akhir: {df_final.shape}")

if __name__ == "__main__":
    run_preprocessing()