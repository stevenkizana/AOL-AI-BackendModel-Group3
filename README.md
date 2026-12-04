# SIGNLY — Backend & Modeling

**SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*) adalah aplikasi web penerjemah bahasa isyarat BISINDO dua arah tanpa login untuk pelajar di seluruh jenjang (**SD, SMP, SMA, dan Perguruan Tinggi**).

Repositori ini memuat **Backend FastAPI (*stateless*)** dan **paket Machine Learning (`ml/`)** untuk klasifikasi 43 kosakata BISINDO berbasis **BiLSTM + Attention Pooling (ONNX)** yang di-deploy ke **Vercel Serverless**. Repositori antarmuka pengguna berada secara terpisah di `AOL-Frontend`.

> **Framing Resmi:** *AI membantu mengenali 43 kosakata BISINDO yang telah divalidasi untuk membantu komunikasi dua arah.*

---

## Isi Repositori

| Folder / File | Keterangan |
|---|---|
| `api/index.py` | Entrypoint ASGI untuk **Vercel Serverless** (membungkus FastAPI + ONNX Predictor) |
| `backend/` | REST API FastAPI (Python 3.12), validasi `SignSequence`, *Confidence Decision Logic*, dan test |
| `ml/` | Paket `bisindo`: ekstraksi fitur tangan + pose atas, training ulang **BiLSTM + Attention**, evaluasi LOSO, ekspor ONNX, artefak (`ml/artifacts/`), dan ekspor skeleton (`ml/exports/skeleton/`) |
| `docs/` | Dokumentasi spesifikasi: [PRD.md](docs/PRD.md), [ARCHITECTURE.md](docs/ARCHITECTURE.md), [SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md), [decisions.md](docs/decisions.md) |
| `BACKEND.md` | Panduan lengkap menjalankan lokal, pengujian, pelatihan ulang model, dan deploy Vercel |
| `AGENTS.md` | Aturan kerja engineering untuk developer & AI agent |
| `requirements.txt` | Dependensi runtime ramping untuk Vercel Serverless (< 250 MB) |
| `vercel.json` | Konfigurasi routing Vercel Serverless ke `api/index.py` |

---

## Endpoint API Utama (Stateless, Tanpa Auth)

| Method | Endpoint | Fungsi |
|---|---|---|
| `POST` | `/api/match/sign` | Menerima sekuens landmark tangan + pose dari MediaPipe, menjalankan inferensi ONNX, dan mengembalikan keputusan (`accepted` / `pending_confirmation` / `rejected`) |
| `GET` | `/api/phrases` | Mengembalikan daftar 43 kosakata BISINDO aktif beserta aliasnya |
| `GET` | `/api/health` | Status server, status pemuatan model ONNX, versi artefak, dan `max_frames` |

---

## Menjalankan Secara Lokal

Panduan lengkap tersedia di **[BACKEND.md](BACKEND.md)**. Ringkasan cepat (Windows PowerShell):

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[test]"
pip install -e ../ml
python serve.py --host 127.0.0.1 --port 8000
```

Cek kesehatan server: `GET http://127.0.0.1:8000/api/health`.
