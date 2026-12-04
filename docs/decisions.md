# Architecture Decision Records (ADR) — SIGNLY

Dokumen ini mencatat seluruh keputusan arsitektural dan produk yang disetujui untuk **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*). Seluruh dokumen lama dari konsep sebelumnya telah digantikan total oleh rangkaian ADR baru ini.

Aturan pengelolaan ADR:
- Keputusan baru ditambahkan secara *append-only* dengan nomor berurutan.
- Keputusan yang sudah disetujui tidak diubah secara diam-diam; perubahan kebijakan wajib dicatat sebagai ADR baru yang secara eksplisit menggantikan (*supersedes*) ADR lama.

---

## ADR-001 — Identitas Produk, Scope MVP, dan Akses Tanpa Login

- **Status:** Disetujui
- **Konteks:** Proyek dirombak total menjadi **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*) untuk membantu komunikasi dua arah antara penyandang disabilitas Tuli dan masyarakat dengar di seluruh jenjang pendidikan (**SD, SMP, SMA, dan Perguruan Tinggi**).
- **Keputusan:**
  1. **Scope MVP ketat:** Hanya mencakup dua fitur inti: (a) **Isyarat BISINDO → Teks** dan (b) **Teks Bahasa Indonesia → Animasi Isyarat BISINDO (Skeleton Visual)**. Seluruh fitur di luar itu (chatbot LLM, akun/login, materi video, unggah PDF, riwayat server, profil, kiosk terpisah, dashboard admin/staf, dan eskalasi JBI) dihapus total.
  2. **Murni teks & visual:** Tidak ada fitur suara (*Text-to-Speech* maupun *Speech-to-Text*).
  3. **Akses instan (*zero-friction*):** Pengguna langsung mengakses tautan Vercel tanpa login atau pendaftaran. Halaman utama (`/`) langsung menampilkan penerjemahan **Isyarat → Teks** (dengan tab beralih ke **Teks → Animasi Isyarat**), dan bagian **Landing Page** ditampilkan saat halaman digulir (*scroll*) ke bawah.
  4. **Framing produk wajib:** *"AI membantu mengenali 43 kosakata BISINDO yang telah divalidasi untuk membantu komunikasi dua arah."*

---

## ADR-002 — Arsitektur Stateless Dua Repositori di Vercel

- **Status:** Disetujui
- **Konteks:** Tanpa akun, chatbot, dan riwayat tersimpan, sistem tidak membutuhkan database persisten maupun layanan eksternal (Supabase/OpenRouter). Namun proyek tetap dipisahkan menjadi dua repositori terpisah (`AOL-Frontend` dan `AOL-BackendModel`) agar pengembangan antarmuka dan pipeline ML/API tetap bersih dan modular.
- **Keputusan:**
  1. **Dua proyek Vercel:** `AOL-Frontend` di-deploy sebagai aplikasi web statis React + Vite di Vercel, sedangkan `AOL-BackendModel` di-deploy sebagai **Vercel Serverless Python (FastAPI + ONNX Runtime)** melalui `api/index.py` dan `vercel.json`.
  2. **Integrasi same-origin:** `AOL-Frontend/vercel.json` melakukan *rewrite* `/api/:path*` ke domain produksi `AOL-BackendModel`.
  3. **Tanpa database (*stateless*):** Supabase Postgres, Supabase Auth, Supabase Storage, dan tabel log dihapus total.
  4. **Kontrak API minimal:** Hanya 3 endpoint publik — `POST /api/match/sign`, `GET /api/phrases`, dan `GET /api/health` — tanpa `device_id` maupun JWT.
  5. **Runtime ramping (< 250 MB):** `requirements.txt` produksi hanya memuat dependensi inferensi ringan (`fastapi`, `starlette`, `uvicorn`, `pydantic`, `numpy`, `onnxruntime`, `pyyaml`); paket training (`torch`, `mediapipe`, `opencv-python`, `scikit-learn`) dipisahkan untuk lingkungan lokal.

---

## ADR-003 — Pemodelan Ulang BiLSTM + Attention untuk 43 Kosakata WL-BISINDO

- **Status:** Disetujui
- **Konteks:** SIGNLY membutuhkan model klasifikasi gestur tingkat kata yang akurat untuk 43 kosakata **WL-BISINDO**, ringan saat inferensi CPU, dan tidak mudah *overfit* pada dataset berukuran kecil (~2.652 klip, 10 penanda tangan).
- **Keputusan:**
  1. **Model utama (dilatih ulang total):** **Bidirectional LSTM (BiLSTM) + Attention Pooling** (2 layer BiLSTM, *attention + mean pooling*, proyeksi embedding, diekspor ke ONNX).
  2. **Fitur input wajib (tangan + pose atas):** Menggunakan 2 tangan × 21 landmark **dan** 7 titik pose tubuh atas (hidung, bahu, siku, pergelangan) dari MediaPipe, dinormalisasi terhadap pusat dan lebar bahu, ditambah fitur kecepatan (*velocity*) dan masker tangan (`[48, 318]`). Tidak menggunakan landmark tangan saja karena posisi tangan terhadap tubuh menentukan makna isyarat BISINDO.
  3. **Penolakan *open-set*:** Melatih 43 kelas kata + **1 kelas `none`** (diam, transisi, gerakan acak), dipadukan dengan kalibrasi *temperature scaling* dan *centroid cosine similarity gate*.
  4. **Baseline & evaluasi:** Menggunakan **BiGRU + Attention** dan/atau **DTW + k-NN** sebagai pembanding eksperimen. Evaluasi wajib menggunakan *Leave-One-Signer-Out* (LOSO) dengan metrik top-1/top-3, macro-F1, confusion matrix, ECE, dan tingkat penolakan kata asing.

---

## ADR-004 — Aturan Tingkat Keyakinan 3 Tingkat di Backend

- **Status:** Disetujui
- **Konteks:** Kesalahan prediksi isyarat yang ditampilkan seolah-olah pasti dapat merusak komunikasi dua arah. Keputusan penerimaan harus konsisten dan tidak boleh hanya bergantung pada Frontend.
- **Keputusan:**
  1. Backend menegakkan 3 tingkat keputusan berdasarkan skor terkalibrasi (4 desimal):
     - `confidence >= 0.85` → `accepted` (langsung ditambahkan ke hasil teks).
     - `0.60 <= confidence < 0.85` → `pending_confirmation` (tampil kartu *"Maksudmu kata ini?"* dengan opsi Konfirmasi / Ulangi).
     - `confidence < 0.60` atau ditolak model (`action == "reject"`) → `rejected` (tampil *"Isyarat belum dikenali"*).
  2. Tidak ada *silent acceptance* di bawah 0,85 dan tidak ada *nearest-match* paksa. Saat `rejected`, `phrase_id` dan `phrase_text` wajib `null`.
  3. Enum lama `escalated_to_jbi` dihapus dan diganti dengan `rejected`.

---

## ADR-005 — Dukungan Mode Pengenalan Satu Kata dan Berurutan

- **Status:** Disetujui
- **Konteks:** Dalam komunikasi nyata, pengguna kadang memperagakan satu kata tunggal, namun sering pula ingin merangkai beberapa kata secara berurutan tanpa harus berhenti total dan menurunkan tangan di setiap kata.
- **Keputusan:**
  1. Frontend menyediakan dua mode tangkap pada fitur **Isyarat → Teks**: **Satu Kata** (*single-word*, `stillHoldMs = 1500 ms`) dan **Berurutan** (*continuous*, `wordPauseMs = 600 ms`, `sentencePauseMs = 2000 ms`).
  2. Setiap segmen kata yang selesai dipotong dikirim secara independen ke `POST /api/match/sign` dan hasilnya disusun berurutan pada panel teks.
  3. Parameter capture di `AOL-Frontend/src/config/capture.config.ts` wajib selalu sinkron dengan `AOL-BackendModel/ml/config/default.yaml`.

---

## ADR-006 — Animasi Skeleton Murni Tanpa Gerakan Buatan (Teks → Isyarat)

- **Status:** Disetujui
- **Konteks:** Sistem lama sempat membuat gerakan prosedural buatan untuk kata di luar kosakata terlatih. Hal ini berisiko menyesatkan pengguna karena gerakan buatan bukan merupakan bahasa isyarat BISINDO yang sah.
- **Keputusan:**
  1. Pada fitur **Teks → Animasi Isyarat**, `SkeletonPlayer` **hanya** memutar rekaman skeleton BISINDO asli untuk 43 kosakata terlatih (`label_00.json` s.d. `label_42.json`).
  2. Generator gerakan prosedural/buatan dihapus total.
  3. Setiap kata yang tidak termasuk 43 kosakata (dan tidak cocok dengan alias-nya) **dilewati animasinya** dan ditandai secara jelas di antarmuka/caption sebagai **"belum tersedia"**.

---

## ADR-007 — Privasi Pemrosesan di Perangkat & Nol Penyimpanan Data Kamera

- **Status:** Disetujui
- **Konteks:** Penggunaan kamera pada pelajar menuntut perlindungan privasi yang ketat.
- **Keputusan:**
  1. Ekstraksi landmark tangan dan pose dijalankan sepenuhnya *on-device* di browser menggunakan MediaPipe WASM & file `.task` lokal. Video/gambar wajah tidak pernah dikirim ke jaringan.
  2. Backend hanya menerima array numerik koordinat landmark, memprosesnya di memori, dan langsung membuangnya setelah respons dikirim.
  3. Tidak ada penyimpanan landmark ke database, file, maupun log aplikasi.
