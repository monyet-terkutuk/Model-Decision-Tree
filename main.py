import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# === 1. Baca dataset ===
file_path = "Dataset.xlsx"
df = pd.read_excel(file_path)

# Normalisasi nama kolom biar seragam
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# === 2. Pisahkan semester ===
sem_ganjil = df[df["Semester"].str.lower() == "ganjil"].copy()
sem_genap = df[df["Semester"].str.lower() == "genap"].copy()

# === 3. Gabungkan data berdasarkan Nama Siswa + Kelas ===
merged = pd.merge(
    sem_ganjil,
    sem_genap,
    on=["Nama_Siswa", "Kelas"],
    suffixes=("_ganjil", "_genap")
)

# === 4. Fitur dan target per mata pelajaran ===
fitur = [
    "Kehadiran_ganjil",
    "Nilai_Matematika_ganjil",
    "Nilai_IPA_ganjil",
    "Nilai_IPS_ganjil",
    "Nilai_B.Indonesia_ganjil",
    "Nilai_B.Inggris_ganjil"
]

target_mapel = {
    "Matematika": "Nilai_Matematika_genap",
    "IPA": "Nilai_IPA_genap",
    "IPS": "Nilai_IPS_genap",
    "B.Indonesia": "Nilai_B.Indonesia_genap",
    "B.Inggris": "Nilai_B.Inggris_genap",
}

models = {}
results = {}

# === 5. Training model per mapel ===
for mapel, target in target_mapel.items():
    X = merged[fitur]
    y = merged[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # === Evaluasi ===
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\n=== {mapel} ===")
    print(f"MAE  : {mae:.2f}")
    print(f"MSE  : {mse:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.2f}")

    # Simpan model
    filename = f"model_prediksi_{mapel.lower().replace('.', '').replace(' ', '_')}.pkl"
    joblib.dump(model, filename)
    print(f"Model {mapel} disimpan sebagai: {filename}")

    models[mapel] = model
    results[mapel] = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

    # === Visualisasi ===
    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_test, y=y_pred)
    plt.xlabel("Nilai Aktual")
    plt.ylabel("Nilai Prediksi")
    plt.title(f"Aktual vs Prediksi ({mapel})")
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')  # garis ideal
    plt.tight_layout()
    plt.savefig(f"scatter_{mapel}.png", dpi=300)
    plt.close()

    # Error distribution
    errors = y_test - y_pred
    plt.figure(figsize=(6, 4))
    sns.histplot(errors, kde=True, bins=10, color='skyblue')
    plt.title(f"Distribusi Error ({mapel})")
    plt.xlabel("Error (Aktual - Prediksi)")
    plt.tight_layout()
    plt.savefig(f"error_dist_{mapel}.png", dpi=300)
    plt.close()

# === 6. Contoh Prediksi ===
contoh = merged.iloc[0]
input_data = [[
    contoh["Kehadiran_ganjil"],
    contoh["Nilai_Matematika_ganjil"],
    contoh["Nilai_IPA_ganjil"],
    contoh["Nilai_IPS_ganjil"],
    contoh["Nilai_B.Indonesia_ganjil"],
    contoh["Nilai_B.Inggris_ganjil"],
]]

print("\n=== Contoh Prediksi Semester Berikutnya ===")
hasil_prediksi = {}
for mapel, model in models.items():
    pred = model.predict(input_data)[0]
    hasil_prediksi[mapel] = round(pred, 2)

print(hasil_prediksi)

# === 7. Ringkasan Hasil Semua Model ===
print("\n=== Ringkasan Evaluasi Semua Model ===")
hasil_df = pd.DataFrame(results).T
print(hasil_df)

# Simpan ke file
hasil_df.to_excel("evaluasi_model.xlsx", index=True)
print("\nEvaluasi disimpan ke evaluasi_model.xlsx")
