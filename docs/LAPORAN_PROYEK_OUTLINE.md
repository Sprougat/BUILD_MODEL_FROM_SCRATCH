# Kerangka Laporan Akhir Proyek Kelompok
## Unified Structure-Aware Diffusion (E3) untuk Restorasi Sketsa Doodle dari Nol (*From Scratch*)

---

### 1. Pendahuluan & Latar Belakang
- **Masalah**: Restorasi (*inpainting*) sketsa doodle 28×28 yang mengalami kerusakan area hilang (*block mask* 40% dan *random mask* 30%) pada 3 kategori (`cat`, `fish`, `house`).
- **Pendekatan**: Membangun model generatif difusi dari nol (*from scratch*) menggunakan metode *Vibe Coding* bersama LLM tanpa menyalin blok kode tutorial.
- **Pembagian Job Desk Tim (4 Anggota)**:
  - **Anggota 1 (Prompt Engineer & LLM Navigator)**: Strategi arsitektur evolusi model A–G → E1 → E2 → E3.
  - **Anggota 2 (Data Pipeline & Preprocessing Engineer)**: Penyiapan dataset QuickDraw (`cat.npy`, `fish.npy`, `house.npy`), manifest SHA-256, dan masking deterministik.
  - **Anggota 3 (Training Loop & Hyperparameter Tuning Engineer)**: Perancangan fungsi loss gabungan, training 4 epoch, evaluasi, dan *freezing* checkpoint.
  - **Anggota 4 (Lead Documentarian, Modularisasi & Demo)**: Refactoring kode modular (`src/`), aplikasi demo interaktif (`app.py`), kompilasi Log Interaksi LLM, dan penyusunan laporan akhir.

---

### 2. Dataset & Data Pipeline
- **Sumber**: Dataset QuickDraw grayscale uint8 28×28 (`uint8/255`), 3 kategori:
  - `cat`: 123.202 total (121.793 train, 500 val)
  - `fish`: 134.150 total (132.750 train, 500 val)
  - `house`: 135.420 total (134.019 train, 500 val)
  - Total split training: **388.562 gambar**, validasi: **1.500 gambar**.
- **Skema Masking**: Grid 7×7 (patch 4×4):
  - Training: 80% *compact block mask* 40% dan 20% *random mask* 30%.
  - Validasi/Testing: deterministik per ID gambar dan seed (`seed=42`).
- *(Lampirkan gambar `docs/dataset_samples.png` hasil dari `scripts/explore_dataset.py`.)*

---

### 3. Evolusi & Arsitektur Model E3
- **Ringkasan Evolusi Sebelumnya**:
  - **A–D (Mini-ViT Patch Regression)**: D mencapai F1 0,71095 pada block 40% (`gate:.16`), tetapi menghasilkan banyak background abu-abu (*gray_bg* 0,30758).
  - **E / E1 / E2-A (Conditional Diffusion)**: Menghasilkan kontur lebih tegas (*gray_bg* turun ke ~0,09243), namun kesulitan menjaga konsistensi struktur global.
  - **E2-Hybrid**: Menggabungkan fitur D ke bottleneck diffusion (F1 0,62955), tetapi membutuhkan dua model terpisah.
- **Arsitektur E3 (`E3-context-film-v1`, total 916.722 parameter)**:
  1. **`ContextEncoder` (~254K parameter)**:
     - Menerima input rusak + mask `[B, 2, 28, 28]` → fitur lokal `[B, 24, 28, 28]` → mid `[B, 48, 14, 14]` → down `[B, 96, 7, 7]` (49 token).
     - Ditambah *positional embedding* & *category embedding* (3 kelas), diproses 2 blok *Pre-Norm Multi-Head Self-Attention* (4 head).
     - Menghasilkan fitur konteks 14×14 `[B, 32, 14, 14]` dan prediksi *stroke coverage* `[B, 1, 14, 14]`.
  2. **Denoiser U-Net Diffusion 3 Skala (~662K parameter)**:
     - Cosine noise schedule 100 timestep; sampling DDIM deterministik 25 langkah.
     - Bottleneck dimodulasi oleh fitur global 7×7 via *FiLM* (`scale` & `shift`), decoder 14×14 menerima prior *coverage*, decoder 28×28 menerima skip lokal.

---

### 4. Fungsi Loss & Konfigurasi Pelatihan
- **Objective**:
  $$\mathcal{L} = \mathcal{L}_{\varepsilon} + 0.025\,\mathcal{L}_{\text{dice}} + 0.06\,\mathcal{L}_{\text{coverage}}$$
  - $\mathcal{L}_{\varepsilon}$: MSE noise pada piksel tersembunyi.
  - $\mathcal{L}_{\text{dice}}$: Soft Dice probabilitas stroke pada estimasi $\hat{x}_0$, diberi bobot reliabilitas $\max(0, (\bar{\alpha}_t - 0.25)/0.75)$.
  - $\mathcal{L}_{\text{coverage}}$: BCE-with-logits terhadap fraksi stroke per sel 2×2.
- **Hyperparameter**: AdamW (`lr=2e-4`, `weight_decay=0.01`), warmup 500 step, cosine decay hingga 10% pada horizon 4 epoch, microbatch 8 × akumulasi 4 (batch efektif 32), gradient clipping 1.0, dijalankan pada GPU RTX 4050 (FP32).

---

### 5. Hasil Evaluasi, Ablation & Rilis Ganda
- **Rilis Ganda E3**:
  - **E3-Best** (step 42.501): profil *Clean & Precise* (Block 40% `gate:.16`: F1 `64,05%`, `gray_bg` `8,69%`, FPR `16,81%`).
  - **E3-Latest** (step 48.572, akhir epoch 4): profil *Complete & Detailed* (Block 40% `gate:.16`: F1 `64,40%`, Recall `63,76%`, Seam F1 `93,03%`, `gray_bg` `9,13%`).
- **Perbandingan dengan Model Sebelumnya (Validation Block 40% · `gate:.16`)**:
  - Model D (Mini-ViT): Stroke F1 `71,10%`, namun `gray_bg` sangat tinggi (`30,76%`, visual berkabut).
  - E2-A (Diffusion + Soft Dice): Stroke F1 `61,54%`, `gray_bg` `9,24%`.
  - E2-Hybrid (ViT + Diffusion): Stroke F1 `62,96%`, `gray_bg` `9,44%`.
  - **E3-Best / E3-Latest (Unified Single Model)**: Stroke F1 `64,05% / 64,40%`, `gray_bg` `8,69% / 9,13%`.
- **Hasil Final Testing Lintas Split (`final-metrics/`)**:

| Split | Jumlah Gambar | E3-Best (`gate:.16`) | E3-Latest (`gate:.16`) | E3-Best (`raw`) | E3-Latest (`raw`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `val` | 1.500 | 0,77432 | 0,77367 | — | — |
| `test` | 1.500 | 0,77403 | 0,77316 | 0,77819 | 0,77686 |
| `old_holdout` | 600 | 0,77643 | 0,77537 | 0,78098 | 0,77922 |
| `fresh` | 600 | 0,77160 | 0,76996 | 0,77549 | 0,77333 |

- **Hasil Ablation Inference pada E3-Best (Block 40%)**:
  - Bypass attention (`no_attention`) menurunkan F1 validasi block sebesar **0,05857** → membuktikan mekanisme *self-attention* global pada 49 token berkontribusi signifikan terhadap struktur restorasi.
  - Menetralkan *coverage* (`neutral_coverage`, prior 0,5) menurunkan F1 sebesar **0,00875**.
- *(Lampirkan grafik `curves-48572.png` dan galeri representatif / failure analysis dari `runs/E3/final/.../galleries/`.)*

---

### 6. Demo Interaktif & Kesimpulan
- Sistem telah dimodularisasi ke paket `src/` dan dibungkus ke aplikasi demo interaktif Gradio (`app.py`) untuk pengujian *real-time*.
- **Keterbatasan & Saran**: Resolusi 28×28 membatasi detail halus pada *block mask* besar; evaluasi *independent holdout* (600 sketsa eksternal baru) dapat menjadi langkah pengujian lanjutan.
