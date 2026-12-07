pbl1-slp-telecom-churn/
├── src/
│   ├── slp_benchmark_viz.py
│   └── slp_detailed_report.py
├── .gitignore
├── README.md
└── requirements.txt

# Prediksi Risiko Churn Pelanggan Telekomunikasi Menggunakan Single Layer Perceptron (SLP)

Proyek **Project-Based Learning (PBL) 1 — Mata Kuliah Jaringan Syaraf Tiruan**, Program Studi Informatika, Universitas Teknologi Yogyakarta.

Repository ini berisi implementasi **Single Layer Perceptron (SLP)** dari nol (*from scratch*) menggunakan **NumPy** (0 *hidden layer*) untuk memprediksi risiko *churn* pelanggan (`is_churn_risk`) pada dataset `sim_telecom_plans.csv`.

## Arsitektur & Metode

- **Model:** Single Layer Perceptron (1 lapis bobot $W$ + 1 bias $b$, tanpa *hidden layer*)
- **Pembagian Data:** 70% Data Latih / 30% Data Uji (`Stratified Split`, `random_state=42`)
- **Fungsi Aktivasi:** `Sigmoid`, `Step`, dan `Tanh`
- **Inisialisasi Bobot:** Random Uniform $[-0.5, 0.5]$ dan Random Normal $\mathcal{N}(0, \sigma^2)$
- **Optimasi:** Mini-Batch Gradient / Perceptron Update Rule

## Pipeline Preprocessing & Feature Engineering

1. **Pembersihan & Penghapusan Kolom ID:** Membuang kolom non-prediktif (`customer_id`, `first_name`, `last_name`, `pincode`).
2. **Feature Engineering (10 Fitur Turunan):**
   - `days_since_recharge` — selisih hari sejak pengisian ulang terakhir
   - `overdue_days` — selisih hari keterlambatan dari masa aktif (`validity_days`)
   - `is_expired` — indikator biner status masa aktif paket
   - `overdue_ratio` — rasio hari sejak isi ulang terhadap masa aktif
   - `price_per_day` — harga paket per hari
   - `price_per_gb` — harga paket per total kuota GB
   - `tenure_years` — lama berlangganan dalam tahun
   - `price_x_tenure` — interaksi harga paket dan lama berlangganan
   - `recharge_month` & `recharge_dow` — bulan dan hari dalam minggu saat isi ulang
3. **Imputasi & Encoding:**
   - Nilai kosong (*missing values*) diisi menggunakan median data latih.
   - *Frequency Encoding* untuk `city` dan `state`.
   - *One-Hot Encoding* untuk `gender`, `telecom_operator`, `sim_type`, `network_generation`, `active_plan_name`, dan `recharge_mode`.
4. **Normalisasi:** `StandardScaler` di-*fit* khusus pada data latih untuk mencegah *data leakage*.

## Struktur File

- `src/slp_benchmark_viz.py` — Skrip pengujian 11 skenario eksperimen (jumlah fitur, *learning rate*, fungsi aktivasi, inisialisasi bobot, dan *seed*) serta ekspor 3 grafik evaluasi (`1_chart_verifikasi_split.png`, `2_chart_perbandingan_eksperimen.png`, `3_chart_kurva_training.png`).
- `src/slp_detailed_report.py` — Implementasi berbasis kelas (`SingleLayerPerceptron`) dengan pencatatan *Binary Cross-Entropy loss*, perhitungan *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, analisis 8 bobot fitur terbesar ($|W|$), dan log 14 eksperimen.

## Cara Menjalankan

1. **Clone repository & masuk ke direktori:**
   ```bash
   git clone [https://github.com/RadityaKama/pbl1-slp-telecom-churn.git](https://github.com/RadityaKama/pbl1-slp-telecom-churn.git)
   cd pbl1-slp-telecom-churn

