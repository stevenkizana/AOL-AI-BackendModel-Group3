# System Design: SIGNLY

Dokumen ini mendefinisikan **perilaku teknis** sistem **SIGNLY** (*Smart Inclusive Gesture Navigator for Learners & Youth*): tanggung jawab komponen, alur *end-to-end*, kontrak REST API, format error, logika keputusan tingkat keyakinan, pipeline fitur & model BiLSTM, state machine *auto-capture*, serta aturan privasi.

---

## 1. Ruang Lingkup & Tanggung Jawab Komponen

| Komponen | Bertanggung Jawab Atas | Tidak Bertanggung Jawab Atas |
|---|---|---|
| **Frontend (`AOL-Frontend`)** | Antarmuka halaman utama (Isyarat → Teks, Teks → Animasi, Landing Page), akses kamera browser, ekstraksi landmark MediaPipe *on-device*, state machine *auto-capture* (mode satu kata & berurutan), tokenisasi teks ke 43 kosakata, pemutaran animasi `SkeletonPlayer`, dan penanda *"belum tersedia"*. | Klasifikasi isyarat, normalisasi fitur model, penentuan threshold keputusan bisnis, atau inferensi ONNX. |
| **Backend (`AOL-BackendModel/backend`)** | REST API stateless (`/api/match/sign`, `/api/phrases`, `/api/health`), validasi request, orkestrasi pemanggilan Modeling beserta timeout, penegakan *Confidence Decision Logic* (0,85 / 0,60), dan penanganan error terstruktur. | Ekstraksi MediaPipe, preprocessing fitur numerik model, pelatihan/kalibrasi model, atau penyimpanan data pengguna. |
| **Modeling (`AOL-BackendModel/ml`)** | Pipeline fitur (kanonikalisasi, interpolasi gap, normalisasi bahu, trimming, resampling `T=48`, velocity), pelatihan ulang **BiLSTM + Attention**, kalibrasi *temperature scaling* & *centroid gate*, ekspor ONNX, dan inferensi `Predictor`. | Menentukan keputusan produk final di luar skor/rekomendasi, atau manajemen HTTP/API. |

---

## 2. Alur End-to-End

### 2.1 Isyarat → Teks (Mode Satu Kata & Berurutan)

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant FE as Frontend (MediaPipe + AutoCapture)
    participant BE as Backend FastAPI
    participant ML as Modeling (BiLSTM ONNX)

    U->>FE: Memperagakan isyarat BISINDO ke kamera
    FE->>FE: Ekstrak landmark tangan (2x21) + pose (33) per frame
    FE->>FE: AutoCapture mendeteksi batas kata (satu kata / jeda berurutan)
    FE->>BE: POST /api/match/sign {sequence, duration_ms}
    BE->>BE: Validasi skema, duration_ms >= 500, jumlah frame <= max_frames
    BE->>ML: predict_sequence(sequence) [timeout 3 detik]
    ML->>ML: Preprocess -> Fitur [1, 48, D] -> BiLSTM ONNX -> Kalibrasi + Centroid Gate
    ML-->>BE: {phraseId, label, confidence, action, topK}
    BE->>BE: Terapkan aturan threshold (0.85 / 0.60)
    BE-->>FE: 200 {phrase_id, phrase_text, confidence, action, top_k}
    FE->>FE: Buang buffer landmark dari memori
    alt action == "accepted"
        FE-->>U: Tambahkan kata ke kotak hasil teks
    else action == "pending_confirmation"
        FE-->>U: Tampilkan kartu konfirmasi "Maksudmu kata ini?" (Konfirmasi / Ulangi)
    else action == "rejected"
        FE-->>U: Tampilkan "Isyarat belum dikenali" + tombol Coba lagi
    end
```

### 2.2 Teks → Animasi Isyarat (Tanpa Gerakan Buatan)

```mermaid
flowchart LR
    T["Input Teks Bahasa Indonesia"] --> N["Normalisasi & Tokenisasi<br/>(lowercase, hapus tanda baca, cek akhiran)"]
    N --> M["Pencocokan Kamus 43 Kata<br/>(frasa terpanjang dulu + alias)"]
    M --> K{"Kata ada di<br/>43 kosakata?"}
    K -- "Ya" --> S["Muat rekaman asli<br/>data/label_XX.json"]
    K -- "Tidak" --> U["Lewati animasi & tandai<br/>'belum tersedia' di caption"]
    S --> P["SkeletonPlayer<br/>Putar berurutan + sorotan kata aktif"]
    U --> P
```

Aturan pencocokan teks (`textMatch.ts`):
- Huruf kecil, normalisasi Unicode NFKC, pembersihan tanda baca, dipecah per spasi.
- Mencocokkan **frasa terpanjang terlebih dahulu** (mis. *"selamat pagi"* atau *"apa kabar"* dicocokkan sebagai satu frasa, bukan dipecah per kata).
- Mendukung `aliases` dari `label_map.json` (mis. *"makasih"* → *Terima kasih*, *"gimana"* → *Bagaimana*) serta sufiks umum (`-nya`, `-lah`, `-kah`, `-pun`).
- Kata di luar 43 kosakata menghasilkan segmen `{ phraseId: null, text: "<kata>", available: false }` yang tidak dianimasikan dan ditampilkan dengan penanda **"belum tersedia"**.

---

## 3. Kontrak REST API

### 3.1 Konvensi Umum
- Base path: `/api`.
- Semua endpoint bersifat **publik & stateless** (tidak membutuhkan header `Authorization` atau `device_id`).
- Request body memakai validasi ketat (`extra="forbid"`): field tak dikenal ditolak dengan `422 VALIDATION_ERROR`.
- Error envelope seragam:
  ```json
  {
    "error": {
      "code": "KODE_ERROR",
      "message": "Pesan ringkas tanpa membocorkan nilai input sensitif"
    }
  }
  ```

### 3.2 Daftar Endpoint

| Method | Path | Request | Response `200 OK` | Error Khusus |
|---|---|---|---|---|
| `POST` | `/api/match/sign` | `{ "sequence": SignSequence, "duration_ms": int (>= 500) }` | `{ "phrase_id": "label_XX" \| null, "phrase_text": str \| null, "confidence": float, "action": "accepted" \| "pending_confirmation" \| "rejected", "top_k": [{ "phrase_id", "phrase_text", "confidence" }] }` | `422 VALIDATION_ERROR`, `413 PAYLOAD_TOO_LARGE`, `503 MODELING_UNAVAILABLE`, `504 MODELING_TIMEOUT`, `500 INTERNAL_ERROR` |
| `GET` | `/api/phrases` | *(kosong)* | `{ "items": [{ "phrase_id": "label_XX", "text": str, "aliases": str[] }] }` (43 kata terlatih) | `503 MODELING_UNAVAILABLE` |
| `GET` | `/api/health` | *(kosong)* | `{ "status": "ok", "modeling": "loaded" \| "unavailable", "model_version": str \| null, "vocabulary_size": int, "max_frames": int }` | — |

### 3.3 Skema `SignSequence`
Harus identik antara Frontend, `backend/app/modeling/sequence.py`, dan `ml/src/bisindo/schema.py`:

```json
{
  "frames": [
    {
      "t_ms": 0.0,
      "hands": [
        {
          "landmarks": [[0.5, 0.6, -0.02], "... (total 21 titik x,y,z)"],
          "handedness": "Right",
          "score": 0.98
        }
      ],
      "pose": [[0.5, 0.3, -0.1, 0.99], "... (total 33 titik x,y,z[,vis]) atau null"]
    }
  ],
  "mirrored": false,
  "width": 1280,
  "height": 720
}
```
Aturan wajib:
- `hands`: 0 hingga 2 elemen (kirim `[]` pada frame tanpa tangan).
- `pose`: key wajib ada (`33` titik atau `null`).
- `t_ms`: monoton tidak menurun, relatif terhadap awal rekaman.
- `width > 0`, `height > 0`, `len(frames) <= max_frames` (default `600`).

---

## 4. Kode Error Terstruktur

| Kode | HTTP | Penyebab | Penanganan di Frontend |
|---|---|---|---|
| `VALIDATION_ERROR` | 422 | Payload tidak sesuai skema, field tambahan, atau `duration_ms < 500` | Jangan retry otomatis; kembalikan ke kondisi siap. |
| `PAYLOAD_TOO_LARGE` | 413 | Jumlah frame melebihi `max_frames` (600) | Tampilkan pesan untuk memperagakan isyarat lebih singkat. |
| `MODELING_TIMEOUT` | 504 | Inferensi melebihi batas 3 detik | Tampilkan pesan server sibuk + tombol Coba lagi. |
| `MODELING_UNAVAILABLE` | 503 | Artefak ONNX belum dimuat atau tidak tersedia | Tampilkan pemberitahuan layanan pengenal sedang tidak tersedia (Teks → Animasi tetap aktif). |
| `INTERNAL_ERROR` | 500 | Kegagalan tak terduga saat inferensi | Tampilkan pesan error umum tanpa prediksi palsu. |

---

## 5. Confidence Decision Logic

Aturan bisnis ditegakkan di Backend (`backend/app/matching/decision.py`):
- Konstanta: `ACCEPT_THRESHOLD = 0.85`, `CONFIRM_THRESHOLD = 0.60`.
- Jika Modeling mengembalikan `action == "reject"` (karena kelas `none`, terlalu pendek, atau kesamaan centroid di bawah ambang), Backend **wajib** mengembalikan `action = "rejected"`, `phrase_id = null`, `phrase_text = null`.
- Selain itu, Backend mengevaluasi `confidence` (4 desimal):
  - `confidence >= 0.85` → `accepted`
  - `0.60 <= confidence < 0.85` → `pending_confirmation`
  - `confidence < 0.60` → `rejected` (dengan `phrase_id = null`, `phrase_text = null`).
- `top_k` hanya bersifat informatif dan **tidak pernah** dipakai untuk memaksakan prediksi saat `rejected`.

---

## 6. Pipeline Fitur & Model BiLSTM + Attention

### 6.1 Pipeline Fitur (`ml/src/bisindo/features.py`)
1. **Canonicalize:** Koreksi rasio aspek (`x *= width/height`), batalkan efek mirror jika `mirrored = true`, lalu petakan tangan ke slot tetap (`slot 0 = tangan kanan`, `slot 1 = tangan kiri`) berdasarkan jarak terdekat ke pergelangan pose.
2. **Interpolate Gaps:** Mengisi jeda deteksi tangan singkat (`<= 5` frame) secara linear dan menginterpolasi pose yang hilang.
3. **Normalize:** Menjadikan pusat bahu sebagai titik asal `(0, 0)` dan lebar bahu sebagai satuan skala `1.0`.
4. **Mask Resting & Trim:** Menyembunyikan tangan yang tergantung istirahat (`wrist_y > 1.35` lebar bahu di bawah garis bahu) dan memangkas frame diam berlebih di awal/akhir tanpa memotong gestur statis di tengah.
5. **Resample:** Menyeragamkan panjang sekuens ke `T = 48` frame.
6. **Feature Vector (`[48, D]`):**
   - Koordinat global 2 tangan `(x, y)`: 84 fitur
   - Koordinat lokal 2 tangan relatif pergelangan & dinormalisasi panjang telapak: 120 fitur
   - Masker keberadaan tangan: 2 fitur
   - 7 titik pose tubuh atas `(x, y)` (indeks MediaPipe `0, 11, 12, 13, 14, 15, 16`): 14 fitur
   - Kecepatan antar-frame (*velocity*) tangan & pose: 84 + 14 = 98 fitur
   - **Total dimensi fitur:** `D = 318` per frame → input tensor `[B, 48, 318]`.

### 6.2 Arsitektur Model Utama: BiLSTM + Attention Pooling
- **Standardisasi Input:** Buffer `(mu, sigma)` dari data latih tersimpan di dalam graf ONNX.
- **Proyeksi Awal:** `Linear(318 -> 256) + LayerNorm + GELU + Dropout(0.3)`.
- **Encoder Sekuens:** 2-layer **Bidirectional LSTM** (`hidden_size = 128` per arah → output `256` per langkah waktu).
- **Pooling:** Gabungan *Attention Pooling* (pembobotan frame paling informatif) dan *Mean Pooling* → vektor `512` → proyeksi embedding `Linear(512 -> 256) + GELU + Dropout`.
- **Classification Head:** `Linear(256 -> 44)` (43 kelas kata + 1 kelas `none`).
- **Output ONNX:** `(logits [B, 44], embedding [B, 256])` untuk *temperature scaling* dan *centroid cosine similarity gate*.

---

## 7. Auto-Capture & Aturan Frontend

### 7.1 Mode Satu Kata (*Single-Word Mode*)
State machine di `src/features/sign-to-text/autoCapture.ts`:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> HAND_DETECTED: tangan terangkat terdeteksi
    HAND_DETECTED --> IDLE: hilang > detectGraceMs sebelum handStableMs
    HAND_DETECTED --> RECORDING: stabil >= handStableMs (pre-roll ikut direkam)
    RECORDING --> PROCESSING: diam >= stillHoldMs / tangan hilang > handLostMs / durasi >= maxRecordMs
    PROCESSING --> IDLE: durasi < minRecordMs (noise, dibuang)
    PROCESSING --> RESULT: respons POST /api/match/sign
    RESULT --> IDLE: selesai / konfirmasi / ulangi
```

### 7.2 Mode Berurutan (*Continuous Mode*)
Diadaptasi dari `ml/scripts/live_continuous.py` untuk memperagakan beberapa kata berturut-turut tanpa menurunkan tangan:
- State: `IDLE → ARMING → WORD ↔ PAUSE → IDLE`.
- Jeda diam singkat (`wordPauseMs = 600 ms`) menutup segmen satu kata dan mengirimkannya ke `/api/match/sign` sembari pengguna melanjutkan isyarat kata berikutnya.
- Jeda panjang (`sentencePauseMs = 2000 ms`) atau tangan diturunkan mengakhiri rangkaian kalimat.
- Segmen kata lebih pendek dari `minWordMs = 400 ms` dibuang sebagai noise; durasi maksimal per kata `maxWordMs = 4000 ms`.

### 7.3 Parameter Capture (Wajib Sinkron FE ↔ ML)
| Parameter | Nilai | Keterangan |
|---|---|---|
| `handStableMs` | 250 ms | Debounce sebelum mulai merekam |
| `detectGraceMs` | 150 ms | Toleransi flicker saat debounce |
| `minRecordMs` | 500 ms | Minimum durasi (mode satu kata) |
| `maxRecordMs` | 8000 ms | Batas atas rekaman (mode satu kata) |
| `stillHoldMs` | 1500 ms | Durasi diam untuk mengakhiri kata (mode satu kata) |
| `handLostMs` | 500 ms | Tangan keluar frame untuk mengakhiri rekaman |
| `motionWindowFrames` | 10 | Jendela rata-rata perpindahan (mode satu kata) |
| `motionThreshold` | 0,008 | Ambang perpindahan ternormalisasi per frame |
| `restMaskY` | 1,35 | Batas tangan istirahat di bawah garis bahu |
| `wordPauseMs` / `sentencePauseMs` | 600 ms / 2000 ms | Pemisah kata & akhir kalimat (mode berurutan) |

### 7.4 Aturan Wajib MediaPipe
1. Gunakan `HandLandmarker` (`numHands: 2`, `runningMode: "VIDEO"`) + `PoseLandmarker` lite dari file `.task` yang identik dengan pipeline training (`ml/mp_models/`).
2. Jalankan deteksi pada frame kamera **asli (tidak di-mirror)** dan kirim `mirrored: false`; efek cermin hanya diterapkan pada CSS tampilan preview.
3. Selalu sertakan `pose`, `width`, dan `height` asli kamera.

---

## 8. Timeout, Batas, & Privasi

| Aspek | Nilai / Aturan |
|---|---|
| Timeout inferensi Modeling (Backend) | 3 detik |
| Timeout request `/api/match/sign` (Frontend) | 4 detik |
| Maksimum frame per request | 600 frame |
| Retensi landmark, gambar, dan video | **0 detik (in-memory only)** — tidak pernah ditulis ke database, file, log aplikasi, maupun dikirim ke pihak ketiga |
| Logging | Jangan pernah mencatat body request landmark ke log server |
