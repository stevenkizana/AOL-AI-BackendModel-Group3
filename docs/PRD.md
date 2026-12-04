# PRD: SIGNLY — Smart Inclusive Gesture Navigator for Learners & Youth

| | |
|---|---|
| **Produk** | **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*) |
| **Status** | Konsep Baru (Rombak Total v1.0) |
| **Dokumen Terkait** | [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) (kontrak API, alur teknis, pipeline fitur & auto-capture), [ARCHITECTURE.md](ARCHITECTURE.md) (arsitektur 2 repo, stack, deployment Vercel), [decisions.md](decisions.md) (ADR SIGNLY), [MODEL_REPORT.md](../ml/artifacts/MODEL_REPORT.md) (evaluasi model BiLSTM) |
| **Urutan Kebenaran** | Instruksi eksplisit pemilik proyek > `decisions.md` > `PRD.md` > `SYSTEM_DESIGN.md` > `ARCHITECTURE.md` > kode |

Dokumen ini menjelaskan **apa** yang dibangun oleh SIGNLY dan **mengapa** sistem ini dirancang demikian. Kontrak teknis dan alur sistem berada di `SYSTEM_DESIGN.md`, sedangkan struktur repositori, tech stack, dan deployment berada di `ARCHITECTURE.md`.

---

## 1. Ringkasan Produk

**SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*) adalah aplikasi web penerjemah dua arah berbasis AI untuk membantu komunikasi antara penyandang disabilitas Tuli dan masyarakat dengar di lingkungan pendidikan.

SIGNLY berfokus pada **dua kemampuan inti**:
1. **Isyarat → Teks (*Sign to Text*):** Mengenali gerakan bahasa isyarat **BISINDO** melalui kamera secara *real-time* (mendukung satu kata maupun rangkaian beberapa kata berurutan) dan menampilkannya sebagai teks Bahasa Indonesia.
2. **Teks → Animasi Isyarat (*Text to Sign*):** Mengubah teks Bahasa Indonesia menjadi animasi gerakan bahasa isyarat BISINDO yang diperagakan oleh **animator skeleton visual**.

SIGNLY dirancang **tanpa hambatan akses (*zero-friction*)**: pengguna cukup membuka tautan hosting Vercel tanpa perlu membuat akun, login, atau mengisi data pribadi, dan langsung diarahkan ke antarmuka utama penerjemahan **Isyarat → Teks**. Bagian **Landing Page** informatif tersedia tepat di bawahnya saat halaman digulir (*scroll*) ke bawah.

---

## 2. Latar Belakang & Masalah

- **Kesenjangan dua arah:** Sebagian besar masyarakat dengar tidak memahami bahasa isyarat BISINDO yang digunakan sehari-hari oleh penyandang disabilitas Tuli. Sebaliknya, bagi banyak penyandang Tuli, bahasa isyarat adalah bahasa pertama secara alami sehingga komunikasi lisan maupun teks Bahasa Indonesia sering kali menimbulkan hambatan pemahaman.
- **Kebutuhan di lingkungan pendidikan:** Pada jenjang sekolah hingga perguruan tinggi, pelajar Tuli perlu berinteraksi secara aktif dengan teman sebaya, guru, dosen, dan staf kampus. Tanpa alat bantu komunikasi dua arah yang cepat dan mudah diakses, pelajar Tuli berisiko tertinggal dalam diskusi maupun sosialisasi sehari-hari.
- **Keterbatasan akses alat bantu:** Banyak solusi serupa menuntut pendaftaran akun, pemasangan aplikasi berat, atau tidak jujur terhadap keterbatasan kosakata AI. SIGNLY hadir langsung di browser, ringan, menjaga privasi video di perangkat pengguna, dan transparan ketika suatu isyarat atau kata belum dikenali.

---

## 3. Target Pengguna

| Persona | Jenjang / Peran | Kebutuhan Utama |
|---|---|---|
| **Pelajar Tuli** | **SD, SMP, SMA, dan Perguruan Tinggi** | Mengomunikasikan maksud melalui isyarat BISINDO agar langsung terbaca sebagai teks, serta memahami pesan teks dari lawan bicara melalui animasi skeleton BISINDO. |
| **Teman Sebaya, Guru, & Dosen (Dengar)** | SD, SMP, SMA, dan Perguruan Tinggi | Memahami isyarat BISINDO pelajar Tuli dalam bentuk teks dan membalas pesan teks yang langsung diperagakan dalam bentuk animasi isyarat. |

Tidak ada pemisahan peran akun. Siapa pun dapat langsung menggunakan SIGNLY melalui satu tautan web yang sama.

---

## 4. Tujuan & Non-Tujuan

### Tujuan
1. Menyediakan penerjemahan **Isyarat BISINDO → Teks** yang responsif di browser untuk 43 kosakata terlatih, baik satu kata per rekaman maupun beberapa kata berurutan.
2. Menyediakan penerjemahan **Teks → Animasi Isyarat BISINDO** berbasis skeleton visual yang akurat sesuai rekaman asli untuk 43 kosakata terlatih.
3. Menjaga **kejujuran sistem**: lebih baik menampilkan *"Isyarat belum dikenali"* (atau menandai kata *"belum tersedia"* pada animasi) daripada memaksakan terjemahan atau gerakan yang salah.
4. Menyediakan akses instan tanpa login, tanpa penyimpanan database pribadi, dan tetap menjaga privasi kamera sepenuhnya di perangkat pengguna.

### Non-Tujuan (Di Luar Scope MVP)
- **Bukan penerjemah kalimat bebas BISINDO umum** — sistem hanya mengenali dan menganimasikan 43 kosakata terlatih dari dataset WL-BISINDO.
- **Tidak ada gerakan animasi buatan/prosedural** untuk kata di luar 43 kosakata.
- **Tidak ada fitur suara** — tidak ada *Text-to-Speech* (TTS) maupun *Speech-to-Text* (STT); seluruh keluaran dan masukan bersifat teks dan visual.
- **Tidak ada akun, login, registrasi, atau database pengguna** (tidak memakai Supabase maupun database persisten).
- **Tidak ada chatbot LLM**, materi video pelajaran, unggah PDF, riwayat tersimpan di server, profil pengguna, dashboard admin/staf, maupun eskalasi JBI.
- **Bukan pengganti guru atau juru bahasa isyarat (JBI).**

---

## 5. Framing Resmi Produk

Kalimat framing yang wajib digunakan di seluruh antarmuka, dokumentasi, dan presentasi:

> **AI membantu mengenali 43 kosakata BISINDO yang telah divalidasi untuk membantu komunikasi dua arah.**

Konsekuensi framing:
- Hindari klaim *"AI menerjemahkan seluruh bahasa isyarat BISINDO secara bebas"*. Secara teknis, pipeline sistem adalah *ekstraksi landmark tangan & pose → klasifikasi kosakata tertutup (43 kelas + kelas penolakan `none`) → verifikasi tingkat keyakinan*.
- Pada arah **Teks → Animasi Isyarat**, kata yang berada di luar 43 kosakata tidak pernah diberikan gerakan buatan; kata tersebut dilewati animasinya dan diberi penanda visual **"belum tersedia"**.

---

## 6. Fitur MVP

SIGNLY hanya memiliki **dua fitur inti** plus informasi pengenalan produk pada halaman yang sama:

| # | Fitur | Ringkasan Perilaku |
|---|---|---|
| **F1** | **Isyarat → Teks** *(Halaman Utama)* | Pengguna membuka tautan utama dan langsung melihat area kamera + panel hasil teks. MediaPipe berjalan di browser untuk mengekstrak landmark tangan & pose atas. Mendukung **mode satu kata** dan **mode berurutan (beberapa kata berturut-turut)**. Hasil dikirim ke Backend Model untuk klasifikasi, lalu ditampilkan sesuai 3 tingkat keyakinan (*diterima*, *konfirmasi*, atau *belum dikenali*). Kata yang diterima tersusun menjadi kalimat/rangkaian teks yang bisa disalin atau dihapus. |
| **F2** | **Teks → Animasi Isyarat** | Pengguna beralih ke mode/tab **Teks → Isyarat**, mengetik kalimat Bahasa Indonesia, lalu menekan putar. Sistem mencocokkan frasa/kata ke 43 kosakata BISINDO (mendukung pencocokan frasa terpanjang dan alias). **SkeletonPlayer** memperagakan animasi rekaman BISINDO asli secara berurutan lengkap dengan *caption* sorotan kata aktif dan kontrol pemutaran (putar/jeda, kecepatan, ulang). Kata yang tidak termasuk 43 kosakata dilewati animasinya dan ditandai jelas sebagai **"belum tersedia"**. |
| **F3** | **Landing Page Terintegrasi** *(Scroll ke Bawah)* | Berada tepat di bawah area aplikasi utama pada rute `/`. Saat pengguna menggulir ke bawah, ditampilkan informasi mengenai latar belakang SIGNLY, cara kerja dua arah, daftar/cakupan 43 kosakata, serta penjelasan transparansi 3 tingkat keyakinan AI. |

---

## 7. Alur Pengguna (*User Flow*)

### Alur 1: Membuka Aplikasi & Isyarat → Teks
1. Pengguna membuka URL Vercel SIGNLY (`/`). Tidak ada halaman login atau formulir pendaftaran.
2. Layar utama langsung menampilkan antarmuka **Isyarat → Teks** beserta pilihan mode (**Satu Kata** / **Berurutan**) dan tab untuk berpindah ke **Teks → Isyarat**.
3. Pengguna mengaktifkan kamera dan mengangkat tangan untuk memperagakan isyarat BISINDO.
4. *Auto-capture* di browser mendeteksi tangan, merekam urutan koordinat landmark (tangan + pose tubuh atas), lalu mengirimkannya ke Backend Model (`POST /api/match/sign`).
5. Backend mengembalikan prediksi beserta keputusan tingkat keyakinan:
   - **≥ 85% (`accepted`):** Kata langsung ditambahkan ke kotak hasil teks.
   - **60% – 84% (`pending_confirmation`):** Muncul kartu konfirmasi *"Maksudmu kata ini?"* dengan tombol **Ya, tambahkan** atau **Ulangi**.
   - **< 60% atau ditolak model (`rejected`):** Muncul pesan *"Isyarat belum dikenali"* dengan opsi **Coba lagi**.
6. Pengguna dapat mengulang untuk menyusun beberapa kata, menyalin hasil teks, atau membersihkan layar.

### Alur 2: Teks → Animasi Isyarat
1. Dari antarmuka utama, pengguna memilih mode/tab **Teks → Isyarat**.
2. Pengguna mengetik teks Bahasa Indonesia (misalnya: *"Halo teman, selamat pagi, apa kabar?"*).
3. Sistem memecah teks menjadi token kata/frasa dan mencocokkannya dengan kamus 43 kosakata BISINDO (termasuk alias seperti *"makasih"* → *Terima kasih*).
4. **SkeletonPlayer** memutar animasi skeleton BISINDO untuk setiap kata yang cocok secara berurutan sambil menyorot kata aktif di caption.
5. Jika ada kata yang tidak termasuk 43 kosakata, kata tersebut tetap tampil di teks dengan label/penanda **"belum tersedia"** dan tidak dianimasikan dengan gerakan buatan.

### Alur 3: Menjelajahi Informasi Produk (Landing Page)
1. Kapan saja dari halaman utama (`/`), pengguna dapat menggulir (*scroll*) ke bawah melewati area penerjemah.
2. Pengguna melihat penjelasan lengkap tentang SIGNLY, masalah yang diselesaikan, cara kerja teknologi, dan batas kemampuan model.

---

## 8. Aturan Tingkat Keyakinan (*Confidence Decision Logic*)

Keputusan tingkat keyakinan adalah aturan bisnis yang ditegakkan secara terpusat di **Backend** (tidak hanya di Frontend):

| Skor Keyakinan Terkalibrasi | `action` Backend | Perilaku di Antarmuka Frontend |
|---|---|---|
| **≥ 0,85** (85% ke atas) | `accepted` | Kata langsung diterima dan ditambahkan ke hasil teks. |
| **0,60 – 0,84** (60% – 84%) | `pending_confirmation` | Tampil kartu konfirmasi *"Maksudmu kata ini?"* beserta persentase, tombol **Ya, tambahkan** dan **Ulangi**. |
| **< 0,60**, atau ditolak oleh model (`none` / di luar centroid) | `rejected` | Tampil *"Isyarat belum dikenali"* + tombol **Coba lagi**. Tidak ada prediksi paksa. |

Prinsip wajib: **tidak ada *silent acceptance* di bawah 0,85** dan **tidak ada *nearest-match* paksa** saat sistem ragu.

---

## 9. Kosakata, Dataset, & Strategi Pemodelan AI

### Dataset & Kosakata (43 Kata)
- **Dataset:** **WL-BISINDO** (tingkat kata, 2.652 klip dari 10 penanda tangan).
- **Kosakata aktif (43 kata, `label_00` s.d. `label_42`):**
  Air, Belajar, Cari, Hari, Ingat, Lagi, Maaf, Makan, Motor, Saya, Terima kasih, Tuli, Apa, Siapa, Kapan, Di mana, Mengapa, Bagaimana, Merah, Kuning, Hijau, Hitam, Dengar, Berangkat, Datang, Teman, Keluarga, Rumah, Pagi, Siang, Sore, Malam, Apa kabar, Baik, Berapa, Bingung, Halo, Kamu, Tidur, Selamat siang, Selamat sore, Selamat pagi, Selamat malam.

### Arsitektur Model & Pelatihan Ulang Total
Model akan **dilatih ulang secara total** menggunakan pendekatan berikut:
- **Model Utama:** **Bidirectional LSTM (BiLSTM) + Attention Pooling** (PyTorch → diekspor ke ONNX untuk inferensi CPU di Backend).
- **Input Fitur (Wajib Tangan + Pose Atas):**
  - 2 tangan × 21 landmark dari MediaPipe `HandLandmarker`.
  - 7 titik pose tubuh atas (hidung, bahu kiri/kanan, siku kiri/kanan, pergelangan kiri/kanan) dari MediaPipe `PoseLandmarker` untuk menormalisasi skala/posisi terhadap lebar bahu serta menangkap lokasi tangan relatif terhadap tubuh.
  - Fitur koordinat global, koordinat lokal relatif terhadap pergelangan, masker keberadaan tangan, dan kecepatan antar-frame (*velocity*), di-resample ke panjang sekuens tetap (`T = 48`).
- **Mekanisme Penolakan (*Open-Set Rejection*):**
  - 43 kelas kata + **1 kelas `none`** (diam, transisi, gerakan acak/bukan isyarat).
  - Kalibrasi probabilitas (*temperature scaling*) + gerbang kesamaan kosinus terhadap *centroid embedding* kelas.
- **Model Pembanding (*Baseline* Evaluasi):**
  - **BiGRU + Attention Pooling** dan/atau **DTW + k-NN** sebagai pembanding objektif dalam laporan evaluasi AI.

### Metodologi & Gerbang Kualitas Evaluasi
| Aspek | Ketentuan |
|---|---|
| **Skema Split** | *Leave-One-Signer-Out* (LOSO) — penanda tangan uji tidak pernah terlihat saat training. |
| **Uji Penolakan** | Kelas `none` + eksperimen *leave-labels-out* untuk mengukur penolakan kata asing. |
| **Metrik Wajib** | Top-1 accuracy, Top-3 accuracy, Macro-F1, F1 per kelas, *Confusion Matrix*, ECE (*Expected Calibration Error*), AUROC *known vs unknown*, serta tabel rasio `accept / confirm / reject`. |
| **Target Kualitas** | Macro-F1 LOSO ≥ 0,80; presisi `accept` ≥ 97%; mayoritas gerakan `none` ditolak; latensi inferensi CPU < 100 ms per sekuens. |

---

## 10. Privasi & Etika

- **Pemrosesan Kamera di Perangkat (*On-Device Vision*):** Video dan gambar wajah pengguna tidak pernah dikirim ke server. Browser hanya mengekstrak koordinat numerik landmark tangan dan pose, lalu membuang buffer segera setelah prediksi selesai.
- **Tanpa Database & Tanpa Pelacakan:** Backend bersifat *stateless*. Tidak ada akun, tidak ada riwayat yang disimpan di server, dan tidak ada penyimpanan landmark atau rekaman pengguna.
- **Kejujuran Aksesibilitas:** Semua status sistem (merekam, memproses, diterima, konfirmasi, belum dikenali) harus tampil secara visual tanpa bergantung pada audio.

---

## 11. Kebutuhan Non-Fungsional

| Area | Target / Ketentuan |
|---|---|
| **Latensi Pengenalan** | `POST /api/match/sign` p95 < 2,5 detik; batas timeout inferensi Modeling 3 detik; target total dari akhir isyarat ke hasil < 3 detik. |
| **Ukuran Runtime Serverless** | Paket runtime `AOL-BackendModel` di Vercel Serverless < 250 MB (hanya dependensi inferensi ONNX + FastAPI, tanpa PyTorch/MediaPipe). |
| **Keandalan & Fallback** | Error dikembalikan dalam format JSON terstruktur (`MODELING_TIMEOUT`, `MODELING_UNAVAILABLE`, `VALIDATION_ERROR`, dll.) agar Frontend menampilkan pesan yang jelas tanpa prediksi palsu. |
| **Aksesibilitas** | Tampilan responsif (desktop & mobile), kontras warna memadai, semua ikon berlabel jelas, mendukung `prefers-reduced-motion`, dan tidak ada animasi berkedip > 3 kali/detik. |
| **Perangkat** | Browser modern dengan dukungan WebAssembly & akses kamera (HTTPS di produksi atau `localhost` saat pengembangan). |

---

## 12. Skenario Uji Utama

| # | Skenario | Hasil yang Diharapkan |
|---|---|---|
| 1 | Membuka URL utama `/` | Langsung masuk ke antarmuka **Isyarat → Teks** tanpa login; scroll ke bawah menampilkan Landing Page. |
| 2 | Isyarat jelas (salah satu dari 43 kata) | Confidence ≥ 0,85 → `accepted`, kata langsung masuk ke kotak hasil teks. |
| 3 | Isyarat agak ambigu | Confidence 0,60–0,84 → `pending_confirmation`, tampil kartu *"Maksudmu kata ini?"* dengan opsi Konfirmasi / Ulangi. |
| 4 | Gerakan acak / kata di luar 43 kosakata | Confidence < 0,60 atau ditolak model → `rejected`, tampil *"Isyarat belum dikenali"*. |
| 5 | Mode berurutan (2–3 kata berturut-turut) | Setiap segmen kata dipisah oleh jeda singkat dan dikenali berurutan menjadi rangkaian teks. |
| 6 | Tangan lewat sekilas (< 250 ms) atau rekaman < 500 ms | Diabaikan sebagai noise, kembali ke kondisi siap tanpa pesan error. |
| 7 | Teks → Animasi dengan kata dalam kosakata | SkeletonPlayer memutar animasi rekaman BISINDO asli secara berurutan dengan caption sorotan aktif. |
| 8 | Teks → Animasi dengan kata di luar 43 kosakata | Kata yang cocok dianimasikan; kata di luar kosakata dilewati dan ditandai jelas **"belum tersedia"**. |
| 9 | Kamera ditolak / Backend tidak terjangkau | Pesan error jelas di layar; mode Teks → Animasi tetap dapat digunakan normal di browser. |

---

## 13. Risiko & Mitigasi

| Risiko | Mitigasi |
|---|---|
| Isyarat salah dikenali dengan keyakinan tinggi | Penegakan 3 tingkat keyakinan (0,85 / 0,60) di Backend, kelas `none`, dan *centroid gate*. |
| Perbedaan kamera dataset WL-BISINDO vs webcam pengguna | Normalisasi koordinat berbasis pusat & lebar bahu, aturan capture konsisten, dan augmentasi saat pelatihan ulang BiLSTM. |
| Cold start / batas ukuran Vercel Serverless | Dependensi runtime ramping (`requirements.txt` tanpa PyTorch/OpenCV/MediaPipe) dan pemuatan model ONNX sekali saat inisialisasi modul. |
| Pengguna mengira semua kata Bahasa Indonesia bisa dianimasikan | Penanda eksplisit **"belum tersedia"** untuk kata di luar 43 kosakata dan framing jelas di Landing Page. |
| Lisensi dataset WL-BISINDO | Perlu dicantumkan dan diverifikasi pada dokumentasi akademik sebelum publikasi terbuka. |
