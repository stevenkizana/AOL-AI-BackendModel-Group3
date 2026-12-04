# AGENTS.md — SIGNLY (Backend + Modeling)

Dokumen ini berisi aturan kerja engineering untuk developer dan AI coding agent di repositori **`AOL-BackendModel`** untuk proyek **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*).

Dokumen ini **bukan pengganti PRD**. Jika terdapat konflik, ikuti urutan prioritas pada bagian **Source of Truth**.

---

## 1. Konteks Produk

**SIGNLY** adalah aplikasi web penerjemah bahasa isyarat BISINDO dua arah tanpa login untuk membantu komunikasi antara penyandang disabilitas Tuli dan masyarakat dengar di seluruh jenjang pendidikan (**SD, SMP, SMA, dan Perguruan Tinggi**).

Dua fitur MVP SIGNLY:
1. **Isyarat → Teks (*Sign to Text*):** Browser mengekstrak landmark tangan (2×21) + pose tubuh atas (33 titik) memakai MediaPipe *on-device* (mendukung mode **satu kata** dan **berurutan**), lalu mengirim sekuens ke Backend (`POST /api/match/sign`). Backend memanggil model **BiLSTM + Attention** (ONNX) untuk mengenali **43 kosakata WL-BISINDO** + kelas `none`, lalu menerapkan aturan 3 tingkat keyakinan.
2. **Teks → Animasi Isyarat (*Text to Sign*):** Berjalan di Frontend menggunakan pencocokan kamus 43 kosakata dan pemutaran rekaman skeleton BISINDO asli (`SkeletonPlayer`). Kata di luar 43 kosakata dilewati dan ditandai **"belum tersedia"** (tanpa gerakan buatan).

Framing produk wajib:
> **AI membantu mengenali 43 kosakata BISINDO yang telah divalidasi untuk membantu komunikasi dua arah.**

---

## 2. Source of Truth & Resolusi Konflik

Urutan prioritas kebenaran:
1. Instruksi eksplisit pemilik proyek untuk task saat ini.
2. `docs/decisions.md` (ADR yang telah disetujui).
3. `docs/PRD.md` (apa dan mengapa).
4. `docs/SYSTEM_DESIGN.md` (kontrak API, pipeline fitur, state machine, privasi).
5. `docs/ARCHITECTURE.md` (struktur repo, stack, deployment Vercel).
6. Implementasi/kode yang sudah ada.
7. Asumsi agent.

**Kode yang ada bukan otomatis benar.** Jika kode bertentangan dengan ADR atau PRD, jangan menganggap kode sebagai kebenaran. Jika perubahan yang diminta bertentangan dengan ADR yang sudah disetujui dan belum ada keputusan baru: **STOP, laporkan konflik, dan tunggu keputusan.**

---

## 3. Batas Tanggung Jawab Backend & Modeling

### Backend (`backend/`)
- **Stack:** Python 3.12, FastAPI, Pydantic, Uvicorn, deploy di **Vercel Serverless** (`api/index.py`).
- **Stateless:** Tidak menggunakan database, tidak ada Supabase, tidak ada autentikasi/JWT, tidak ada LLM/OpenRouter.
- **Tanggung jawab:** REST API (`/api/match/sign`, `/api/phrases`, `/api/health`), validasi request ketat (`extra="forbid"`), orkestrasi pemanggilan Modeling beserta timeout (3 detik), penegakan *Confidence Decision Logic*, dan format error terstruktur.
- **Dilarang di Backend:** Mengimplementasikan normalisasi landmark, ekstraksi fitur model, preprocessing ML, atau inferensi model secara langsung di luar boundary `app/modeling/`.

### Modeling (`ml/`)
- **Model Utama:** **BiLSTM + Attention Pooling** (43 kelas kata + 1 kelas `none`, input tangan + 7 titik pose atas, `[48, 318]`, ekspor ONNX).
- **Pembanding / Baseline:** BiGRU + Attention dan/atau DTW + k-NN.
- **Tanggung jawab:** Ekstraksi fitur (`features.py`), augmentasi, training ulang, kalibrasi (*temperature scaling* + *centroid gate*), evaluasi LOSO, ekspor ONNX, dan antarmuka `Predictor`.
- **Dilarang di Modeling:** Menentukan kontrak HTTP atau keputusan produk di luar skor & rekomendasi advisory.

---

## 4. Aturan Keputusan Keyakinan (*No Silent Acceptance*)

Aturan ini ditegakkan di Backend (`backend/app/matching/decision.py`):
- `action` dari Modeling `== "reject"` → Backend wajib mengembalikan `action: "rejected"`, `phrase_id: null`, `phrase_text: null`.
- `confidence >= 0.85` → `accepted`.
- `0.60 <= confidence < 0.85` → `pending_confirmation`.
- `confidence < 0.60` → `rejected` (`phrase_id: null`, `phrase_text: null`).

**Larangan keras:**
- Jangan pernah mengubah ambang 0,85 / 0,60 tanpa ADR baru.
- Jangan pernah melakukan *silent acceptance* di bawah 0,85.
- Jangan pernah memakai `top_k` untuk memaksakan hasil saat `rejected`.

---

## 5. Aturan Privasi & Keamanan

- Landmark, gambar, dan video pengguna **tidak pernah** ditulis ke database, file, log aplikasi, maupun dikirim ke pihak ketiga.
- Semua input diproses di memori lalu dibuang setelah respons dikembalikan.
- Jangan pernah menambahkan logging request body secara global.
- Validasi input tetap wajib di Backend (`duration_ms >= 500`, `len(frames) <= max_frames`, struktur landmark valid) meskipun Frontend sudah memvalidasi.

---

## 6. Kontrol Scope & Disiplin Perubahan

- **Prinsip:** *Smallest correct change.*
- **Di luar scope (jangan dibuat):** Login/registrasi, database/Supabase, chatbot LLM, TTS/STT, gerakan animasi buatan, materi video, unggah PDF, dashboard admin/staf, kiosk terpisah, eskalasi JBI.
- **Batas Vercel Serverless:** Jaga `requirements.txt` di root repo agar tetap ramping (< 250 MB). Jangan memasukkan `torch`, `mediapipe`, `opencv-python`, atau `scikit-learn` ke `requirements.txt` produksi.
- **Error terstruktur:** Jangan mengandalkan generic `500` untuk semua kegagalan; gunakan kode stabil (`VALIDATION_ERROR`, `PAYLOAD_TOO_LARGE`, `MODELING_TIMEOUT`, `MODELING_UNAVAILABLE`, `INTERNAL_ERROR`).

---

## 7. Pengujian Wajib

Setiap perubahan perilaku Backend atau Modeling wajib disertai test yang relevan:
- **Decision logic:** Uji nilai batas `0.00`, `0.59`, `0.60`, `0.84`, `0.85`, `1.00`, serta kondisi `action == "reject"` dari Modeling.
- **Endpoint `/api/match/sign`:** Request valid, request invalid (`duration_ms < 500`, field ekstra), frame melebihi batas (`413`), confidence tinggi/sedang/rendah, timeout (`504`), dan model tidak tersedia (`503`).
- **Modeling:** Parity input/output ONNX, bentuk tensor `[B, 48, 318]`, dan konsistensi `label_map.json` (43 kata).

---

## 8. Kondisi Berhenti (*Stop Conditions*)

Agent **wajib berhenti dan bertanya** sebelum mengubah kode jika:
1. Permintaan bertentangan dengan ADR di `docs/decisions.md`.
2. Perubahan akan mematahkan kontrak API antara `AOL-BackendModel` dan `AOL-Frontend` tanpa persetujuan.
3. Perubahan membutuhkan penambahan database, layanan pihak ketiga, atau dependensi besar yang mengancam batas 250 MB Vercel Serverless.
4. Ada aturan bisnis atau parameter evaluasi yang ambigu dan harus ditebak.
