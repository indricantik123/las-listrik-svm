# WeldSVM — Sistem Klasifikasi Tingkat Kekuatan Sambungan Las Listrik Berbasis Web

Aplikasi web berbasis arsitektur **Client-Server (REST API)** yang dibangun sesuai `Blueprint Aplikasi las listrik.docx` dan `Analisisi Research Gap las listrik.docx`.

## Fitur Utama (Sesuai Sitemap Blueprint)

1. **Dashboard (Beranda)** — Ringkasan dataset aktif, akurasi & F1-Score model SVM terbaik, peningkatan dibanding SVM Default, total riwayat prediksi, serta grafik ringkas pengaruh variabel.
2. **Manajemen Dataset** — Upload `.csv`/`.xlsx`, validasi kolom otomatis, unduh template CSV, pemilihan dataset aktif, statistik deskriptif (`mean`, `std`, `min`, `median`, `max`, `missing`), distribusi kelas, **Heatmap Korelasi**, dan pratinjau data.
3. **Pelatihan & Optimasi Model** — Konfigurasi rasio *split* (`80:20`, `75:25`, `70:30`, `85:15`), `K-Fold CV` (`k=3, 5, 10`), `StandardScaler` / `MinMaxScaler`, optimasi hyperparameter otomatis (**GridSearchCV** / **RandomizedSearchCV** untuk `kernel`, `C`, `γ`), log proses training, perbandingan metrik **SVM Default vs SVM Teroptimasi**, dan **Confusion Matrix** berdampingan.
4. **Klasifikasi / Prediksi Baru** — Form parameter pengelasan dinamis (arus, tegangan, kecepatan, jenis elektroda, ketebalan plat, sudut pengelasan), kalkulator *Heat Input* langsung (`kJ/mm`), output kelas kekuatan, probabilitas/confidence score, dan rekomendasi teknis.
5. **Analisis Pengaruh Variabel (XAI)** — Peringkat pengaruh variabel (*Bar Chart*), sebaran dampak (*Beeswarm Plot*), dan arah pengaruh (`Positif`, `Negatif`, `Non-Linear`). Menggunakan **SHAP (KernelExplainer)** jika paket `shap` terpasang, atau **Permutation Importance + Kontribusi Marginal (Baseline-Delta)** secara default agar ringan dan kompatibel penuh di Python 3.13.
6. **Riwayat Prediksi** — Tabel log prediksi dengan pencarian, filter kelas, serta ekspor ke **CSV** dan **PDF**.
7. **File Explorer Proyek** — Pohon direktori proyek read-only dan pratinjau isi file teks langsung dari antarmuka web.

## Struktur Folder Proyek

```text
las-listrik-svm/
├── README.md
├── start.bat                          # Launcher sekali klik (Windows)
├── requirements.txt
├── backend/
│   ├── main.py                        # FastAPI server + REST API + static SPA
│   ├── config.py                      # Konfigurasi path, fitur, parameter grid
│   ├── database.py                    # Skema SQLite: datasets, model_evaluations, prediction_logs
│   ├── schemas.py                     # Validasi request/response Pydantic
│   └── services/
│       ├── dataset_service.py         # Upload, validasi, statistik & korelasi
│       ├── ml_service.py              # Pipeline preprocessing, SVM Default vs GridSearchCV, joblib
│       ├── xai_service.py             # Permutation Importance / SHAP & beeswarm plot
│       └── export_service.py          # Ekspor riwayat prediksi ke CSV & PDF
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/
│       ├── api.js
│       ├── charts.js                  # Grafik SVG interaktif (100% offline)
│       ├── app.js
│       └── pages/
│           ├── dashboard.js
│           ├── dataset.js
│           ├── training.js
│           ├── predict.js
│           ├── analysis.js
│           ├── history.js
│           └── explorer.js
├── data/
│   ├── sample_las_smaw.csv            # Data simulasi SMAW awal (240 baris)
│   └── uploads/                       # Dataset unggahan pengguna
├── models/                            # Artifact pipeline SVM (.joblib)
├── notebooks/
│   └── eksperimen_svm_las_listrik.py  # Skrip eksperimen standalone
└── tests/
    └── test_api.py                    # Pengujian otomatis endpoint REST API
```

## Endpoint REST API

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `POST` | `/api/dataset/upload` | Unggah & validasi dataset `.csv`/`.xlsx` |
| `GET` | `/api/dataset/summary` | Statistik deskriptif, distribusi kelas, korelasi & pratinjau |
| `POST` | `/api/model/train` | Jalankan preprocessing, split/CV, SVM Default & optimasi, simpan `.joblib` |
| `GET` | `/api/model/evaluation` | Perbandingan performa SVM Default vs SVM Teroptimasi |
| `GET` | `/api/analysis/feature-importance` | Skor pengaruh variabel & data beeswarm plot |
| `POST` | `/api/predict` | Prediksi kelas kekuatan sambungan & simpan log |
| `GET` | `/api/predictions/history` | Daftar riwayat prediksi (filter & pencarian) |
| `GET` | `/api/predictions/export/csv` | Unduh riwayat prediksi dalam format CSV |
| `GET` | `/api/predictions/export/pdf` | Unduh riwayat prediksi dalam format PDF |
| `GET` | `/api/explorer` | Struktur direktori proyek (read-only) |

## Cara Menjalankan

### Cara Cepat (Windows)
Klik dua kali `start.bat`. Browser akan otomatis membuka:
- Aplikasi Web: `http://127.0.0.1:8000`
- Dokumentasi Swagger API: `http://127.0.0.1:8000/docs`

### Manual via Terminal
```powershell
cd "d:\PAK ROFI\las-listrik-svm"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Menjalankan Pengujian Otomatis
```powershell
cd "d:\PAK ROFI\las-listrik-svm"
.\.venv\Scripts\python.exe -m pytest -v
```

### Menjalankan Eksperimen ML Standalone
```powershell
cd "d:\PAK ROFI\las-listrik-svm"
.\.venv\Scripts\python.exe notebooks\eksperimen_svm_las_listrik.py
```

## Catatan Penting Data Simulasi

File `data/sample_las_smaw.csv` yang dibuat otomatis pada saat awal adalah **data simulasi/sintetis** (240 baris) untuk mendemonstrasikan seluruh alur aplikasi dan menguji *pipeline* ML. Untuk kebutuhan laporan dan sidang Tugas Akhir, unggah dataset hasil uji laboratorium/lapangan SMAW Anda sendiri melalui menu **Manajemen Dataset** lalu jalankan ulang **Pelatihan & Optimasi**.
