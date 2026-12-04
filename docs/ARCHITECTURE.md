# Architecture: SIGNLY

Dokumen ini menjelaskan **struktur dan runtime** ekosistem **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*): arsitektur dua repositori di Vercel, tech stack, tata letak folder, penyimpanan klien, variabel lingkungan, cara menjalankan secara lokal, dan deployment.

Kebutuhan produk ada di [PRD.md](PRD.md), kontrak API dan alur teknis ada di [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md), dan catatan keputusan arsitektur ada di [decisions.md](decisions.md).

---

## 1. Gambaran Arsitektur Tingkat Tinggi

SIGNLY terdiri dari **dua repositori terpisah** yang keduanya di-deploy ke **Vercel** dan dihubungkan melalui *rewrite* `/api/*`. Sistem bersifat sepenuhnya ***stateless* (tanpa database, tanpa autentikasi, tanpa layanan pihak ketiga)**.

```mermaid
flowchart LR
    subgraph Browser["Browser Pengguna (AOL-Frontend · React + Vite · Vercel)"]
        UI["Halaman Utama (/)<br/>Isyarat → Teks | Teks → Isyarat<br/>+ Landing Page (scroll ke bawah)"]
        MP["MediaPipe Tasks Vision<br/>(WASM + .task lokal, on-device)"]
        TOK["Tokenizer Kamus 43 Kata<br/>(textMatch.ts)"]
        SK["SkeletonPlayer<br/>(43 klip rekaman BISINDO asli)"]
        LS[("localStorage<br/>preferensi tampilan saja")]
        UI --- MP
        UI --- TOK --- SK
        UI --- LS
    end

    subgraph Serverless["Backend + Model (AOL-BackendModel · FastAPI · Vercel Serverless)"]
        API["FastAPI REST API<br/>/api/match/sign<br/>/api/phrases<br/>/api/health"]
        DEC["Confidence Decision Logic<br/>(≥ 0,85 / 0,60–0,84 / < 0,60)"]
        ML["bisindo.predict.Predictor<br/>(ONNX Runtime CPU · BiLSTM + Attention)"]
        API --> DEC --> ML
    end

    UI -- "HTTPS JSON landmark<br/>/api/* (Vite proxy / Vercel rewrite)" --> API
```

### Prinsip Runtime Utama
1. **Tanpa Database & Tanpa Akun:** Tidak ada Supabase, PostgreSQL, Auth/JWT, Storage eksternal, maupun LLM/OpenRouter. Seluruh permintaan diproses di memori lalu dibuang (*privacy-first*).
2. **Pemodelan *In-Process*:** Paket `bisindo` berjalan di dalam proses FastAPI menggunakan `onnxruntime` CPU, bukan service HTTP terpisah. Model dimuat sekali saat inisialisasi modul (`api/index.py` / `lifespan`).
3. **Pemrosesan Kamera *On-Device*:** MediaPipe (`HandLandmarker` + `PoseLandmarker`) berjalan sepenuhnya di browser memakai aset WASM & file `.task` lokal. Video/gambar kamera tidak pernah meninggalkan perangkat pengguna.
4. **Teks → Animasi Berjalan Lokal di Browser:** Pencocokan teks ke 43 kosakata dan pemutaran animasi `SkeletonPlayer` menggunakan aset rekaman skeleton JSON lokal sehingga tetap berjalan instan meskipun Backend tidak sedang dihubungi.

---

## 2. Tech Stack

### Repo `AOL-BackendModel` (Python 3.12)

| Lapisan | Paket | Peran | Masuk Runtime Vercel? |
|---|---|---|---|
| **API Server** | `fastapi`, `starlette`, `uvicorn` | REST API, validasi request, CORS, error envelope | Ya |
| **Validasi & Konfigurasi** | `pydantic`, `pyyaml` | Validasi skema `SignSequence` dan pembacaan config | Ya |
| **Inferensi ML** | `onnxruntime`, `numpy` | Inferensi model ONNX BiLSTM + Attention di CPU | Ya |
| **Pelatihan & Evaluasi ML** | `torch`, `onnx`, `scikit-learn`, `mediapipe`, `opencv-python`, `pandas`, `matplotlib`, `tqdm` | Ekstraksi landmark dataset, pelatihan ulang BiLSTM, kalibrasi, evaluasi LOSO, ekspor ONNX | **Tidak** (hanya lokal/training) |
| **Pengujian** | `pytest`, `httpx` | Unit test, API/contract test, dan test pipeline ML | **Tidak** |

> Batas ukuran bundle Vercel Serverless adalah **250 MB**. Oleh karena itu `requirements.txt` di root repo hanya memuat dependensi runtime ramping (`fastapi`, `starlette`, `uvicorn`, `pydantic`, `numpy`, `onnxruntime`, `pyyaml`).

### Repo `AOL-Frontend` (Node.js 20+)

| Kategori | Paket | Peran |
|---|---|---|
| **Core** | `react`, `react-dom`, `typescript`, `vite` | SPA React + TypeScript |
| **Styling & Ikon** | `tailwindcss`, `@tailwindcss/vite`, `lucide-react`, `clsx`, `tailwind-merge` | Desain antarmuka responsif |
| **Animasi** | `framer-motion`, `gsap`, `@gsap/react` | Transisi UI dan animasi bagian Landing Page |
| **Computer Vision** | `@mediapipe/tasks-vision` + model `.task` lokal | Ekstraksi landmark tangan (2×21) & pose (33) di browser |
| **Hosting** | Vercel (`vercel.json`) | Build statis + rewrite `/api/*` ke `AOL-BackendModel` |

---

## 3. Struktur Repositori (Target Arsitektur SIGNLY)

```text
AOL-BackendModel/                    # Repo Backend + Modeling (Vercel Serverless)
├── api/
│   └── index.py                     # Entrypoint Vercel Serverless (ASGI FastAPI)
├── backend/
│   ├── app/
│   │   ├── api/                     # Router: sign.py, phrases.py, health.py, errors.py
│   │   ├── matching/                # decision.py (threshold 0.85/0.60), sign.py
│   │   ├── modeling/                # client.py (Predictor + timeout), contract.py, sequence.py
│   │   ├── errors.py                # Domain exceptions terstruktur
│   │   └── main.py                  # Factory create_app, CORS, lifespan, error handler
│   ├── tests/                       # Unit test & API contract test
│   ├── pyproject.toml
│   └── serve.py                     # Launcher uvicorn lokal
├── ml/
│   ├── artifacts/                   # Artefak ONNX aktif (model.onnx, centroids.npy, label_map.json, thresholds.json, MODEL_REPORT.md)
│   ├── config/default.yaml          # Konfigurasi fitur, training BiLSTM, kalibrasi, & auto-capture
│   ├── exports/skeleton/            # Rekaman skeleton 43 kata (label_00..42.json) untuk disinkronkan ke FE
│   ├── mp_models/                   # hand_landmarker.task, pose_landmarker_lite.task
│   ├── scripts/                     # Skrip demo lokal (live_demo.py, live_continuous.py), export_skeleton.py, evaluasi
│   ├── src/bisindo/                 # Paket ML: schema, features, augment, models/ (bilstm, gru, dtw), train, calibrate, evaluate, export, predict
│   └── tests/                       # Test paket bisindo
├── docs/                            # PRD.md, ARCHITECTURE.md, SYSTEM_DESIGN.md, decisions.md
├── AGENTS.md                        # Aturan engineering untuk developer & AI agent
├── BACKEND.md                       # Panduan teknis menjalankan, testing, training, & deploy backend
├── README.md
├── requirements.txt                 # Dependensi runtime ramping untuk Vercel Serverless
├── vercel.json                      # Routing seluruh request ke api/index.py
└── .vercelignore                    # Mengecualikan file training, tests, dan artefak non-runtime

AOL-Frontend/                        # Repo Frontend (Vercel Static + API Rewrite)
├── models/                          # Salinan hand_landmarker.task & pose_landmarker_lite.task
├── public/                          # logo, favicon, dev-samples; public/mediapipe/ disalin otomatis saat build
├── scripts/                         # copy-mediapipe.mjs, sync-vocabulary.mjs, sync-skeletons.mjs
├── src/
│   ├── components/                  # Komponen UI reusable & ErrorBoundary
│   ├── config/                      # app.config.ts, capture.config.ts, confidence.config.ts
│   ├── data/                        # vocabulary.ts (43 kata + aliases dari label_map.json)
│   ├── features/
│   │   ├── sign-to-text/            # MediaPipe tracking, autoCapture (single & continuous), panel Isyarat → Teks
│   │   ├── text-to-sign/            # Input teks, tokenizer 43 kata, penanda "belum tersedia", panel Teks → Isyarat
│   │   └── skeleton-animation/      # SkeletonPlayer, processSkeleton, registry, data/label_00..42.json (tanpa gerakan buatan)
│   ├── landing/                     # Seksi Landing Page (muncul saat scroll ke bawah di halaman utama)
│   ├── services/                    # matching.service.ts (/api/match/sign), textMatch.ts
│   ├── state/                       # SettingsContext (preferensi tampilan lokal)
│   ├── App.tsx                      # Halaman utama tunggal (/)
│   └── main.tsx
├── PRD.md
├── ARCHITECTURE.md
├── SYSTEM_DESIGN.md
├── decisions.md
├── README.md
├── package.json
├── vite.config.ts
└── vercel.json                      # Rewrite /api/* ke domain Vercel AOL-BackendModel
```

---

## 4. Rute & Tata Letak Frontend

SIGNLY menggunakan struktur **satu halaman utama (`/`)** tanpa autentikasi:

| Bagian pada `/` | Fungsi |
|---|---|
| **Bagian Atas (*Above the Fold*) — Workspace Penerjemah** | Langsung aktif saat halaman dibuka. Default menampilkan tab **Isyarat → Teks** (kamera, pilihan mode Satu Kata / Berurutan, indikator status, hasil teks, tombol salin/hapus) dengan pengalih cepat ke tab **Teks → Animasi Isyarat** (input teks, SkeletonPlayer, caption sorotan, label *"belum tersedia"*). |
| **Bagian Bawah (*Scroll Down*) — Landing Page** | Informasi pengenalan SIGNLY: latar belakang masalah, cara kerja dua arah, cakupan 43 kosakata BISINDO, dan penjelasan 3 tingkat keyakinan AI. |

---

## 5. Penyimpanan Klien

Karena SIGNLY tidak memakai database atau akun, penyimpanan klien bersifat minimal dan lokal per perangkat:

| Kunci / Store | Lokasi | Isi | Masa Hidup |
|---|---|---|---|
| `signly.settings` | `localStorage` | Preferensi tampilan (ukuran teks, ukuran caption, kecepatan animasi skeleton) | Per perangkat |
| Buffer capture | Memori JS (`autoCapture.ts`) | Frame koordinat landmark rekaman aktif | Dibuang segera setelah prediksi selesai |
| Hasil teks sementara | Memori React state | Rangkaian kata hasil terjemahan sesi aktif | Hilang saat reload atau tombol Hapus |

---

## 6. Variabel Lingkungan

### `AOL-BackendModel`
| Variabel | Wajib | Fungsi |
|---|---|---|
| `CORS_ALLOW_ORIGINS` | Opsional (Produksi) | Daftar origin Frontend yang diizinkan (dipisah koma). Tidak wajib jika Frontend memakai Vercel rewrite same-origin `/api/*`; default mengizinkan `localhost`. |
| `MODEL_ARTIFACTS_DIR` | Opsional | Override path direktori artefak ONNX (default `ml/artifacts`). |

### `AOL-Frontend` (Build-time Vite)
| Variabel | Wajib | Fungsi |
|---|---|---|
| `VITE_API_BASE_URL` | Ya | `/` (memakai Vite proxy saat dev atau Vercel rewrite di produksi) atau URL penuh Backend. |
| `VITE_BACKEND_URL` | Dev saja | Target proxy `/api` saat `npm run dev`, default `http://127.0.0.1:8000`. |
| `VITE_HTTPS` | Opsional | Set `1` (`npm run dev:https`) untuk menguji kamera dari perangkat lain di jaringan lokal via HTTPS self-signed. |

---

## 7. Menjalankan Secara Lokal

### 1. Backend + Model (`AOL-BackendModel`)
```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
pip install -e ../ml
python serve.py --host 127.0.0.1 --port 8000
```
Verifikasi dengan membuka `http://127.0.0.1:8000/api/health`.

### 2. Frontend (`AOL-Frontend`)
```powershell
npm install
npm run dev
```
Buka `http://localhost:5174`. Permintaan `/api/*` otomatis diproksikan ke `http://127.0.0.1:8000`.

---

## 8. Deployment (Dua Proyek di Vercel)

1. **Deploy `AOL-BackendModel` ke Vercel:**
   - Import repositori `AOL-BackendModel` sebagai proyek Vercel.
   - Vercel otomatis mendeteksi Python 3.12 (`.python-version`), `requirements.txt`, `vercel.json`, dan entrypoint `api/index.py`.
   - Catat URL produksi backend (misalnya `https://signly-backend-model.vercel.app`).
2. **Deploy `AOL-Frontend` ke Vercel:**
   - Pastikan tujuan *rewrite* `/api/:path*` di `AOL-Frontend/vercel.json` mengarah ke URL produksi `AOL-BackendModel`.
   - Set environment variable `VITE_API_BASE_URL=/`.
   - Build command `npm run build` otomatis menjalankan `scripts/copy-mediapipe.mjs` sehingga file WASM & `.task` MediaPipe tersaji langsung dari domain SIGNLY tanpa CDN eksternal.

---

## 9. Sinkronisasi Antar Repo

Setiap kali model BiLSTM selesai dilatih ulang dan artefak di `AOL-BackendModel/ml/artifacts/` atau `ml/exports/skeleton/` diperbarui:
1. Jalankan `node scripts/sync-vocabulary.mjs` di `AOL-Frontend` untuk menyinkronkan `src/data/vocabulary.ts` dari `ml/artifacts/label_map.json`.
2. Jalankan `node scripts/sync-skeletons.mjs` di `AOL-Frontend` untuk menyinkronkan file `label_00.json` s.d. `label_42.json`.
3. Pastikan parameter `AOL-Frontend/src/config/capture.config.ts` selalu identik dengan bagian `capture:` pada `AOL-BackendModel/ml/config/default.yaml`.
