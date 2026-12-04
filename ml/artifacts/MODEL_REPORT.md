# Model Report — SIGNLY BISINDO Gesture Recognizer (WL-BISINDO)

> **Status:** Menunggu hasil **pelatihan ulang total** model utama **BiLSTM + Attention Pooling** untuk 43 kosakata WL-BISINDO. Seluruh angka evaluasi pada laporan ini akan diisi setelah eksperimen LOSO, kalibrasi, dan ekspor ONNX selesai dijalankan.

---

## 1. Spesifikasi Model Utama (Target Pelatihan Ulang)

| Komponen | Spesifikasi |
|---|---|
| **Arsitektur Utama** | **Bidirectional LSTM (BiLSTM) + Attention Pooling** (2 layer BiLSTM, *attention + mean pooling*, proyeksi embedding) |
| **Baseline Pembanding** | **BiGRU + Attention Pooling** dan/atau **DTW + k-NN** |
| **Dataset** | **WL-BISINDO** (tingkat kata, 2.652 klip, 10 penanda tangan) |
| **Kosakata** | **43 kelas kata** (`label_00` s.d. `label_42`) + **1 kelas penolakan `none`** |
| **Input Fitur** | 2 tangan × 21 landmark + 7 titik pose tubuh atas (hidung, bahu, siku, pergelangan) dari MediaPipe, dinormalisasi terhadap pusat & lebar bahu, ditambah kecepatan antar-frame (*velocity*) → tensor `[B, 48, 318]` |
| **Mekanisme Penolakan** | Kelas `none` (diam, transisi, gerakan acak) + kalibrasi *temperature scaling* + *centroid cosine similarity gate* |
| **Format Runtime** | ONNX (`ml/artifacts/model.onnx`), inferensi CPU via `onnxruntime` di Vercel Serverless |

### Daftar 43 Kosakata (`label_00` s.d. `label_42`)
Air, Belajar, Cari, Hari, Ingat, Lagi, Maaf, Makan, Motor, Saya, Terima kasih, Tuli, Apa, Siapa, Kapan, Di mana, Mengapa, Bagaimana, Merah, Kuning, Hijau, Hitam, Dengar, Berangkat, Datang, Teman, Keluarga, Rumah, Pagi, Siang, Sore, Malam, Apa kabar, Baik, Berapa, Bingung, Halo, Kamu, Tidur, Selamat siang, Selamat sore, Selamat pagi, Selamat malam.

---

## 2. Protokol Evaluasi & Gerbang Kualitas

Pelatihan ulang wajib dievaluasi menggunakan skema **Leave-One-Signer-Out (LOSO)** (penanda tangan uji tidak pernah dilihat saat training) dan eksperimen *open-set* (*leave-labels-out* + kelas `none`).

| Metrik | Target Gerbang Kualitas | Hasil BiLSTM *(diisi pasca-training)* | Baseline BiGRU *(diisi pasca-training)* | Baseline DTW-kNN *(opsional)* |
|---|---|---|---|---|
| **Top-1 Accuracy (LOSO)** | — | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* |
| **Top-3 Accuracy (LOSO)** | — | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* |
| **Macro-F1 (LOSO)** | **≥ 0,80** | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* |
| **Presisi `accepted` (≥ 0,85)** | **≥ 97%** | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* |
| **Penolakan `none` (di bawah confirm)** | **≥ 90%** | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* |
| **ECE (setelah kalibrasi)** | Semakin rendah semakin baik | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | — |
| **Latensi Inferensi CPU** | **< 100 ms / sekuens** | *Menunggu pelatihan ulang* | *Menunggu pelatihan ulang* | — |

---

## 3. Pemetaan Keputusan Keyakinan

Skor mentah terkalibrasi dipetakan ke skala kontrak Backend SIGNLY (ADR-004):
- `confidence >= 0.85` → `accepted`
- `0.60 <= confidence < 0.85` → `pending_confirmation`
- `confidence < 0.60` atau ditolak oleh `none` / *centroid gate* → `rejected` (`phraseId = null`, `label = null`)

---

## 4. Kontrak Integrasi (`bisindo.predict.Predictor`)

```python
from bisindo.predict import Predictor

predictor = Predictor()                 # memuat ml/artifacts/ sekali saat startup
result = predictor.predict_json(payload)
# -> {
#      "phraseId": "label_10" | None,
#      "label": "Terima kasih" | None,
#      "confidence": 0.9312,
#      "action": "accept" | "confirm" | "reject",
#      "reason": None | "none_class" | "far_from_centroid" | "too_short",
#      "topK": [{"phraseId": ..., "label": ..., "confidence": ...}],
#      "debug": {"raw_confidence": ..., "centroid_sim": ..., "none_prob": ...}
#    }
```

---

## 5. Keterbatasan yang Diketahui

- Pengenalan bersifat **tingkat kata** untuk 43 kosakata WL-BISINDO, bukan terjemahan tata bahasa kalimat BISINDO bebas.
- Variasi pencahayaan, sudut kamera, dan penanda tangan baru tetap dapat memengaruhi akurasi sehingga langkah konfirmasi (`0,60–0,84`) dan penolakan (`< 0,60`) wajib dipertahankan.
- Lisensi resmi dataset WL-BISINDO perlu dikonfirmasi dan dicantumkan sebelum publikasi terbuka.
