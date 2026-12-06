# Dokumentasi Backend & Modeling — SIGNLY

Dokumen ini menjelaskan cara kerja, struktur folder, cara menjalankan server secara lokal, pengujian, pipeline pelatihan ulang model **BiLSTM + Attention**, serta deployment **Vercel Serverless** untuk repositori `AOL-BackendModel` milik **SIGNLY**.

---

## 1. Gambaran Umum

Backend **SIGNLY** dibangun dengan **Python 3.12 + FastAPI** dan menjalankan model pengenalan isyarat BISINDO berbasis **ONNX Runtime** secara *in-process* (tanpa server ML terpisah dan tanpa database).

Alur utama:
1. **Pengenalan Isyarat (`POST /api/match/sign`):**
   - Memvalidasi payload `SignSequence` (`frames`, `hands`, `pose`, `width`, `height`, `duration_ms >= 500`, `frames <= max_frames`).
   - Memanggil `bisindo.predict.Predictor` dengan batas timeout **3 detik**.
   - Menegakkan 3 tingkat keputusan bisnis di backend:
     - `confidence >= 0.85` → `accepted`
     - `0.60 <= confidence < 0.85` → `pending_confirmation`
     - `confidence < 0.60` atau ditolak model → `rejected` (`phrase_id = null`, `phrase_text = null`)
2. **Daftar Kosakata (`GET /api/phrases`):**
   - Menyajikan daftar 43 kosakata aktif (`label_00` s.d. `label_42`) langsung dari `ml/artifacts/label_map.json`.
3. **Healthcheck (`GET /api/health`):**
   - Melaporkan status server, status pemuatan model ONNX, versi artefak, jumlah kosakata, dan batas `max_frames`.

---

## 2. Struktur Folder Penting

```text
AOL-BackendModel/
├── api/
│   └── index.py              # Entrypoint Vercel Serverless (FastAPI + eager load Predictor)
├── backend/
│   ├── app/
│   │   ├── api/              # Router: sign.py, phrases.py, health.py, errors.py
│   │   ├── matching/         # Confidence Decision Logic (0.85 / 0.60)
│   │   ├── modeling/         # Boundary wrapper Predictor + timeout handling + skema SignSequence
│   │   ├── errors.py         # Domain exception classes & kode error terstruktur
│   │   └── main.py           # App factory (create_app), CORS, lifespan, error handlers
│   ├── tests/                # Unit test & API contract test
│   ├── pyproject.toml        # Dependensi lokal & konfigurasi pytest
│   └── serve.py              # Launcher uvicorn lokal
├── ml/
│   ├── artifacts/            # Artefak ONNX aktif + centroids.npy + thresholds.json + label_map.json + MODEL_REPORT.md
│   ├── config/default.yaml   # Konfigurasi fitur, training BiLSTM, kalibrasi, & auto-capture
│   ├── exports/skeleton/     # Rekaman skeleton 43 kata untuk disinkronkan ke Frontend
│   ├── mp_models/            # Model MediaPipe (.task) untuk ekstraksi dataset
│   ├── scripts/              # live_demo.py, live_continuous.py, export_skeleton.py, evaluasi
│   └── src/bisindo/          # Paket ML: schema, features, augment, models/, train, calibrate, evaluate, export, predict
├── requirements.txt          # Dependensi runtime ramping untuk Vercel Serverless (< 250 MB)
├── vercel.json               # Routing seluruh request ke api/index.py
└── .vercelignore             # Mengecualikan file training, tests, dan file non-runtime
```

---

## 3. Menjalankan Secara Lokal

> **Prasyarat:** Python **3.12** terpasang di sistem.

### A. Persiapan Awal (Sekali Saja)

**Windows (PowerShell):**
```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e ".[test]"
pip install -e ../ml
```

**macOS / Linux:**
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[test]"
pip install -e ../ml
```

*(Opsional)* Jika ingin mengubah origin CORS lokal, set variabel lingkungan `CORS_ALLOW_ORIGINS` (default sudah mengizinkan `http://localhost:5174` dan `http://127.0.0.1:5174`).

### B. Menjalankan Server Backend Lokal

```powershell
cd backend
.\.venv\Scripts\python.exe serve.py --host 127.0.0.1 --port 8000
```

Atau dengan *auto-reload* saat pengembangan:
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verifikasi server berjalan:
```powershell
curl http://127.0.0.1:8000/api/health
```

---

## 4. Menjalankan Pengujian (`pytest`)

**Test Backend:**
```powershell
cd backend
.\.venv\Scripts\pytest.exe tests/ -q
```

**Test Paket ML (`bisindo`):**
```powershell
cd ml
..\backend\.venv\Scripts\pytest.exe tests/ -q
```

---

## 5. Pelatihan Ulang Model (BiLSTM + Attention)

Untuk melatih ulang model dari dataset **WL-BISINDO**, pasang paket training tambahan (`torch`, `onnx`, `scikit-learn`, `mediapipe`, `opencv-python`, `pandas`, `matplotlib`, `tqdm`) dari `ml/requirements.txt` di environment lokal, lalu sesuaikan `paths.videos_dir` di `ml/config/default.yaml`.

Jalankan seluruh pipeline secara terpadu dari folder `ml/` (otomatis mendeteksi GPU CUDA jika tersedia, mem-backup `ml/artifacts/` lama sebelum ekspor, dan menulis `ml/artifacts/MODEL_REPORT.md`):
```powershell
# 1. Cek konfigurasi & kesiapan dataset tanpa menulis artefak
python -m bisindo.pipeline --dry-run

# 2. Jalankan penuh: prepare -> LOSO -> open-set hidden -> kalibrasi -> final 3-seed -> ONNX export -> report
python -m bisindo.pipeline --stage all --model bilstm --seeds 42 43 44

# (Opsional) Lewati ekstraksi jika ml/data/landmarks/*.npz sudah ada + jalankan baseline BiGRU & DTW
python -m bisindo.pipeline --stage all --skip-extract --baselines
```

Tahapan yang dijalankan (juga bisa dipanggil satuan via `--stage prepare|loso|hidden|calibrate|final|export|report`):
1. **Ekstraksi landmark** (2 tangan × 21 + 33 pose) menggunakan `ml/mp_models/` + quality control.
2. **Evaluasi LOSO (*Leave-One-Signer-Out*)** untuk model utama **BiLSTM + Attention** serta baseline pembanding (**BiGRU + Attention** / **DTW + k-NN**).
3. **Kalibrasi** (*temperature scaling* + *centroid cosine gate*) untuk memetakan skor ke ambang 0,85 / 0,60.
4. **Pelatihan final** pada seluruh penanda tangan & **ekspor ke `ml/artifacts/model.onnx`** beserta uji paritas numerik ONNX.
5. **Pembuatan laporan otomatis `ml/artifacts/MODEL_REPORT.md`** dengan metrik evaluasi aktual, lalu sinkronkan kosakata/skeleton ke `AOL-Frontend`.

---

## 6. Deployment ke Vercel Serverless

Repositori ini dikonfigurasi untuk deploy langsung ke **Vercel** melalui `api/index.py`, `vercel.json`, `requirements.txt`, `.python-version` (`3.12`), dan `.vercelignore`:
1. Hubungkan repositori `AOL-BackendModel` ke proyek **Vercel**.
2. Pastikan ukuran bundle produksi tetap di bawah batas **250 MB** (hanya dependensi di `requirements.txt` root dan artefak inferensi di `ml/artifacts/` yang ikut ter-deploy).
3. Setelah deploy berhasil, salin URL produksi Vercel dan masukkan sebagai target *rewrite* `/api/:path*` di `AOL-Frontend/vercel.json`.
4. Uji endpoint `https://<domain-backend>.vercel.app/api/health` untuk memastikan model ONNX termuat dengan status `"modeling": "loaded"`.

ngetes