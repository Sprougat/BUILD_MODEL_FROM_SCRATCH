# Materi Slide Presentasi & Pembagian Bicara (4 Anggota)
## Proyek: DoodleRestore — Unified Structure-Aware Diffusion (E3) *From Scratch*

---

### Slide 1 — Judul & Pembagian Peran Tim
- **Judul:** *DoodleRestore: Unified Structure-Aware Diffusion (E3) From Scratch untuk Restorasi Sketsa 28×28*
- **Metode:** Vibe Coding bersama LLM (ChatGPT + Codex + Antigravity), 100% dilatih dari nol tanpa copy-paste tutorial.
- **Pembagian 4 Peran (sesuai Panduan Hal. 2):**
  1. **Anggota 1 (Prompt Engineer & LLM Navigator):** Strategi prompting & evolusi arsitektur A–G → E1 → E2 → E3.
  2. **Anggota 2 (Data Pipeline & Preprocessing Engineer):** Dataset Quick, Draw! (392.772 gambar), deduplikasi SHA-256, `mmap`, dan skema masking `block 40%` & `random 30%`.
  3. **Anggota 3 (Training Loop & Hyperparameter Tuning Engineer):** Loss gabungan (`MSE + Soft Dice + Coverage BCE`), training 4 epoch (48.572 step), ablation, dan *dual-checkpoint freezing*.
  4. **Anggota 4 (Lead Documentarian, Modularisasi & Demo — BAGIAN KAMU):** Kompilasi Log Interaksi LLM (sesuai template), modularisasi paket `src/`, skrip verifikasi SHA-256 (`scripts/verify_e3.py`), dan aplikasi demo interaktif `app.py` (Gradio).

---

### Slide 2 — Latar Belakang & Masalah
- **Masalah:** Mengisi ulang (*inpainting*) bagian hilang sebesar 30% (*random*) hingga 40% (*compact block*) pada sketsa 28×28 (`cat`, `fish`, `house`).
- **Tantangan utama:** Model regresi berbasis MSE (Mini-ViT A–D) menghasilkan *gray blur* karena merata-ratakan banyak kemungkinan bentuk garis yang wajar (*multimodal*).
- **Solusi:** Beralih ke pendekatan **Plausible Sketch Completion** berbasis **Diffusion Model + Konteks Global**.

---

### Slide 3 — Dataset & Data Pipeline
- Dataset Quick, Draw! grayscale 28×28 (`uint8/255`):
  - `cat`: 123.202 | `fish`: 134.150 | `house`: 135.420 (total 392.772 gambar).
  - Split beku anti-leakage: `train` 388.562, `val` 1.500, `test` 1.500, `old_holdout` 600, `fresh` 600.
- Pembacaan berbasis `mmap` agar hemat RAM & lancar di RTX 4050 (6 GB VRAM).

---

### Slide 4 — Evolusi Eksperimen (Vibe Coding Journey)
- **A–D (Mini-ViT):** F1 tinggi (`71,10%`), tapi `gray_bg` sangat kotor (`30,76%`).
- **E / E1 / E2-A (Conditional Diffusion):** Garis tegas dan bersih (`gray_bg` turun ke `9,24%`), tapi struktur global lemah (`F1 61,54%`).
- **E2-Hybrid:** Menggabungkan fitur D ke diffusion (`F1 62,96%`), tapi butuh 2 model terpisah.
- **E3 (Unified Single Model):** Menyatukan konteks CNN + Self-Attention 49 token + Coverage 14×14 + U-Net Diffusion dalam 1 model (**916.722 parameter**).

---

### Slide 5 — Arsitektur & Fungsi Loss E3
- **`ContextEncoder` (~254K param):** CNN lokal 28×28 & 14×14 + 2 blok *Multi-Head Self-Attention* (4 head, 49 token 7×7) + prediksi *coverage* 14×14.
- **Denoiser U-Net Diffusion (~662K param):** Cosine schedule 100 langkah, DDIM deterministik 25 langkah, conditioning 3 skala (FiLM bottleneck 7×7, *coverage prior* 14×14, skip lokal 28×28).
- **Loss:** `L = L_noise + 0.025 * L_dice + 0.06 * L_coverage`.

---

### Slide 6 — Grafik Training & Hasil Evaluasi Final
- *(Tempel gambar `curves-48572.png` di slide ini!)*
- **Dual Release:**
  - **E3-Best (Step 42.501 — Clean & Precise):** Val `0,77432` | Test `0,77403` | Old Holdout `0,77643` | Fresh `0,77160`.
  - **E3-Latest (Step 48.572 — Complete & Detailed):** Val `0,77367` | Test `0,77316` | Old Holdout `0,77537` | Fresh `0,76996`.
- **Ablation Study:** Mematikan *attention* menurunkan F1 block sebesar **0,05857** → membuktikan *self-attention* global berperan besar.

---

### Slide 7 — Arsitektur Kode Modular, Demo Live & Log Interaksi LLM (BAGIAN PRESENTASIMU!)
- **Kontribusi Rekayasa & Integrasi:**
  - Memecah notebook eksperimen 50 sel menjadi paket Python modular (`src/config.py`, `dataset.py`, `model.py`, `diffusion.py`, `inference.py`) + verifikasi integritas SHA-256 (`scripts/verify_e3.py`).
  - Membangun **Aplikasi Demo Interaktif (`app.py`, Gradio)** dengan 3 mode: Eksplorasi Dataset `.npy`, **Kanvas Gambar Live**, dan Upload Eksternal (perbandingan langsung E3-Best vs E3-Latest + visualisasi *Coverage 14×14* & Ablation).
  - Mengompilasi **Log Interaksi LLM** (5 sesi kronologis + 2 tautan aktif ChatGPT & Codex).
- **Demo Singkat:** Jalankan `python app.py` → tunjukkan restorasi langsung pada gambar `cat`/`fish`/`house` dan coba gambar di kanvas!
