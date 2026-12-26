# Prediksi Kuat Tekan Beton

## Masalah
Kuat tekan beton baru diketahui lewat uji tekan, umumnya pada umur 28 hari. Mencoba banyak
campuran memakan waktu dan bahan.

## Tujuan
Memperkirakan kuat tekan (MPa) dari komposisi campuran dan umur beton.

## Data
`concrete.csv`: 1.030 baris, 8 fitur dan 1 target. Setelah 25 baris ganda dibuang: 1.005 baris.

## Cara
1. Membuang baris ganda.
2. Membagi data 80% latih dan 20% uji (`random_state=42`).
3. Membandingkan 7 model dengan validasi silang 5-fold pada data latih.
4. Melatih XGBoost (`n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8`).

## Hasil (data uji)
| Model | MAE (MPa) | RMSE (MPa) | R² |
|---|---|---|---|
| Linear Regression | 8,90 | 11,19 | 0,580 |
| XGBoost | **2,89** | **4,33** | **0,937** |

## Analisis
### Alasan memilih XGBoost
| Model | MAE validasi silang | R² | MAE campuran baru | R² campuran baru |
|---|---|---|---|---|
| Linear Regression | 8,04 | 0,597 | 8,32 | 0,576 |
| SVR | 4,42 | 0,840 | 4,50 | 0,840 |
| Neural network (64, 32) | 3,91 | 0,888 | 5,14 | 0,811 |
| Random Forest | 3,75 | 0,893 | 4,35 | 0,854 |
| Hist Gradient Boosting | 3,24 | 0,918 | 4,23 | 0,861 |
| Gradient Boosting | 3,19 | 0,918 | 4,09 | 0,862 |
| XGBoost | **3,10** | **0,922** | **4,06** | **0,871** |

- XGBoost memberi kesalahan terkecil pada kedua pengujian, walau selisihnya dengan Gradient
  Boosting sangat kecil.
- Linear Regression jauh tertinggal, jadi hubungan bahan dan kekuatan tidak cukup digambarkan
  dengan garis lurus.
- "Campuran baru" berarti komposisi yang diuji tidak ada di data latih. Kesalahannya naik ke
  sekitar 4,1 MPa. Angka ini digunakan untuk memperkirakan performa pada resep baru.

### Faktor paling berpengaruh
Umur, semen, lalu air. Hal ini menunjukkan apa yang dipakai model, belum membuktikan sebab-akibat.

### Keterbatasan
- 90% kesalahan validasi silang berada di bawah 6,8 MPa, sisanya bisa lebih besar. Pada campuran
  yang benar-benar baru, kesalahannya cenderung makin lebih besar.
- Hanya berlaku untuk rentang dan jenis bahan yang mirip dengan data.
- Tidak menggantikan uji tekan laboratorium.

## Menjalankan
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
`python train.py --compare` menghitung ulang perbandingan model.
