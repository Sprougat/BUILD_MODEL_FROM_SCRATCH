# LOG INTERAKSI LLM — KELOMPOK [Isi Nama Kelompok]
## Proyek: DoodleRestore — Unified Structure-Aware Diffusion (E3) *From Scratch*

> Dokumen ini disusun mengikuti format resmi **Bagian 5: Template/Contoh Log Interaksi LLM** pada *Panduan Proyek Kelompok: Vibe Coding Generative AI From Scratch*.
> Seluruh tautan sesi chat LLM bersifat aktif dan dapat diverifikasi langsung.

### Daftar Tautan Sesi Chat LLM
1. **Perancangan Prompt, Analisis Hasil & Strategi Eksperimen (ChatGPT — ~490 giliran, 19–29 Nov 2026):**
   https://chatgpt.com/share/6b0c2763-276c-83ec-946e-b2f1c1c1c418
2. **Implementasi Kode, Debugging & Pipeline Eksperimen (Codex — 36 blok giliran):**
   https://chatgpt.com/s/cx_6b0c26a81df08191ac61c17f995e8e8e
3. **Modularisasi Kode, Aplikasi Demo Interaktif & Dokumentasi (Antigravity / LLM — 29 Nov 2026):**
   [Sertakan tautan share link / ekspor chat sesi ini]

---

## Sesi 1 — Inisiasi Proyek, Setup Environment & Pipeline Awal Mini-ViT (`Doodle.ipynb`)
- **Tanggal Sesi:** 19/11/2026 – 20/11/2026
- **Target Modul:** Setup environment lokal (RTX 4050, Python 3.11.9, PyTorch CUDA), pipeline dataset awal Quick, Draw! (`cat`, `fish`, `house`), dan refactoring alur `PIPELINE_MODE`.
- **Tautan Sesi Chat:**
  - ChatGPT: https://chatgpt.com/share/6b0c2763-276c-83ec-946e-b2f1c1c1c418
  - Codex: https://chatgpt.com/s/cx_6b0c26a81df08191ac61c17f995e8e8e

### KRONOLOGI PROMPT & RESPONS:
1. **TAHAP INISIASI (Meminta Kode Awal)**
   - **Prompt Kelompok:**
     > *"aku diberi tugas kelompok ini, ini disuruh ngapain ... kenapa ga langsung aja ke aku training dan uji maksimalkan agar dapat output terbaik. dan untuk struktur file aku udah bener belum"*
     > *(diteruskan ke Codex)*: *"Tulis kode langsung ke notebook — Master Prompt Codex for DoodleRestore (Mini ViT from scratch pada Quick, Draw! cat, fish, house di RTX 4050)"*
   - **Alasan Khusus:** Memastikan seluruh arsitektur dibangun 100% dari nol sesuai larangan copy-paste tutorial di panduan PDF, serta mengoptimalkan GPU lokal RTX 4050 (6 GB VRAM) dibanding bergantung pada sesi Colab.
   - **Output Model:** Terbentuk notebook awal `Doodle.ipynb` lengkap dengan loader dataset, masking `random 30%` dan `block 40%`, arsitektur Mini Vision Transformer (*patch 4×4*), serta training loop awal.

2. **TAHAP PENANGANAN EROR / DEBUGGING**
   - **Pesan Eror / Kendala dari Notebook:**
     - Bug pada **Tahap 13** (*block vs random masking*) dan beberapa sel memerlukan pengaturan flag `True/False` manual sehingga tidak bisa *Run All* sekaligus.
     - Mismatch kernel Python global vs `.venv (3.11.9)` dan peringatan `TqdmWarning: IProgress not found`.
   - **Prompt Perbaikan ke LLM:**
     > *"ini outputnya, btw kenapa ini process nya dipisah dan harus running masing masing diganti true false gitu si? kenapa sekali running ga running itu semua aja sekalian, biar aku langsung tau output nya"*
     > *"aku lihat random mask 30% hasilnya udah bagus, tapi block mask 40% masih jelek. gimana lagi ... masih sama astaga, ada blur nya gitu"*
   - **Analisis & Solusi Kelompok:**
     - Codex memperbaiki 3 bug awal termasuk bug masking Tahap 13 dan menyatukan alur eksekusi menjadi satu variabel `PIPELINE_MODE` (`audit`, `pilot`, `full`, `showcase`).
     - LLM mendiagnosis akar masalah *blur* pada Block 40%: `stroke_weight=0.0` dan regresi MSE murni merata-ratakan beberapa kemungkinan posisi garis menjadi kabut abu-abu (Block 40% Recall `94,79%`, tetapi Precision hanya `52,73%`).
     - **Pelajaran yang diambil:** Regresi MSE murni tidak cukup untuk area hilang besar (*multimodal completion*); diperlukan pendekatan skala data penuh dan fungsi loss/generatif yang lebih tepat.

---

## Sesi 2 — Scaling Dataset Penuh (388.562 Gambar) & Eksperimen Mini-ViT A–D
- **Tanggal Sesi:** 21/11/2026 – 22/11/2026
- **Target Modul:** Pipeline dataset skala penuh berbasis `mmap` + deduplikasi hash (tanpa *data leakage*), serta eksperimen arsitektur A, B, C, dan D.
- **Tautan Sesi Chat:**
  - ChatGPT: https://chatgpt.com/share/6b0c2763-276c-83ec-946e-b2f1c1c1c418
  - Codex: https://chatgpt.com/s/cx_6b0c26a81df08191ac61c17f995e8e8e

### KRONOLOGI PROMPT & RESPONS:
1. **TAHAP INISIASI (Scaling & Eksperimen A–D)**
   - **Prompt Kelompok:**
     > *"nih setelah aku cek masih ngeblur, ada eksperimen yang bisa di implementasikan ga agar model nya mendekati perfect? ... dan aku mau revisi eksperiment yang kali ini aku aja yang running dan training nya, codex bagian kerjain code nya aja"*
     > *(diteruskan ke Codex)*: *"DOODLERESTORE — FULL DATASET SCALING & RECONSTRUCTION IMPROVEMENT"* dan *"EXPERIMENT A: EXTENDED FULL TRAINING (24.000 → 48.000 STEPS)"*.
   - **Alasan Khusus:** Audit menemukan `per_class=5000` hanya memakai 3,8% (15.000 dari 392.772 gambar). Scaling penuh dengan deduplikasi SHA-256 dan split validasi/test/holdout beku diperlukan agar evaluasi tetap adil dan bebas kebocoran data.
   - **Output Model:**
     - **Exp A:** Scaling ke 388.562 gambar + curriculum masking (`val` naik ke `0,69439` di step 38.500).
     - **Exp B:** Pembobotan foreground-aware.
     - **Exp C:** Dual-head Mini-ViT (*stroke occupancy* + *intensity*; Block F1 `70,80%`).
     - **Exp D:** Category-conditioned Mini-ViT (Block 40% F1 `71,10%`, Recall `87,96%`, namun `gray_bg` masih tinggi di `30,76%`).

2. **TAHAP PENANGANAN EROR / DEBUGGING**
   - **Pesan Eror / Kendala dari Notebook:**
     - Ditemukan **bug dimensi gradien pada Candidate A** saat penyelidikan *blur* otonom.
     - Keterbatasan RAM/VRAM RTX 4050 6 GB saat memuat ratusan ribu gambar.
   - **Prompt Perbaikan ke LLM:** Meminta Codex mengaudit bentuk tensor/gradien dan mengisolasi pembacaan `.npy` dengan `mmap_mode='r'` + deduplikasi hash.
   - **Analisis & Solusi Kelompok:** Bug dimensi gradien diperbaiki dan loader berbasis `mmap` memungkinkan training stabil pada 388.562 gambar tanpa kehabisan memori. Namun, uji visual membuktikan keluarga ViT regresi (A–D) tetap menghasilkan *gray halo* meski F1 tinggi.

---

## Sesi 3 — Transisi ke Diffusion Model (E, E1, F, G) & Seri Refinement E2 (`Doodle_Experiments.ipynb`)
- **Tanggal Sesi:** 23/11/2026 – 27/11/2026
- **Target Modul:** Tiny U-Net DDPM/DDIM *from scratch* (E, E1), guidance hibrida (F, G), serta fine-tuning Soft Dice & bottleneck fusion (`E2-A`, `E2-B`, `E2-C`, `E2-Hybrid`).
- **Tautan Sesi Chat:**
  - ChatGPT: https://chatgpt.com/share/6b0c2763-276c-83ec-946e-b2f1c1c1c418
  - Codex: https://chatgpt.com/s/cx_6b0c26a81df08191ac61c17f995e8e8e

### KRONOLOGI PROMPT & RESPONS:
1. **TAHAP INISIASI (Pivot ke Diffusion & E2-Hybrid)**
   - **Prompt Kelompok:**
     > *"nah intinya gitu lah aku maunya codex mikir gimana caranya dia ngelakuin eksperiment sampai dapat evaluasi matriks yang maksimal dan gambar output yang mendekati sempurna tapi tetap mengikuti arahan dan larangan dari PDF yang sudah kuberikan"*
     > *"ada ga eksperiment lain atau cara lain untuk meningkatkan hasil dari rekonstruksi nya ... secara data memang naik ya, kalau secara visual menurutmu gimana"*
   - **Alasan Khusus:** Membedakan *Accurate Reconstruction* (regresi kabur) dari *Plausible Sketch Completion* (kontur tegas dan bersih melalui proses difusi).
   - **Output Model:**
     - **E / E1:** Diffusion kondisional menghasilkan garis jauh lebih bersih (`gray_bg` turun drastis dari ~30,8% ke ~9,2%).
     - **E2-A:** Penambahan Soft Dice meningkatkan Block 40% F1 (`61,39% → 61,54%`).
     - **E2-Hybrid:** Menggabungkan fitur token Model D ke bottleneck diffusion, mencapai skor validasi `0,764210`, Block 40% F1 `62,96%`, dan `gray_bg` `9,44%`.

2. **TAHAP PENANGANAN EROR / DEBUGGING**
   - **Pesan Eror / Kendala dari Notebook:**
     - `FileNotFoundError` pada Experiment F saat `PIPELINE_MODE="full"` dijalankan sebelum `pilot` menyimpan `last.pt`.
     - Error resolusi path relatif dan state `best_path` saat resume di `Doodle_Experiments.ipynb`.
     - **Early stop pada Exp G (step 1.250):** *Adaptive Spatial Guidance* dari Model D ternyata memberi kenaikan F1 yang sangat kecil sekaligus menurunkan kebersihan visual.
   - **Prompt Perbaikan ke LLM:**
     > *"ada yang error ya?"* / *"kok pas di freezing gini ya outputnya? gambarnya jadi kurang akurat"*
   - **Analisis & Solusi Kelompok:**
     - Path checkpoint dan logika resume diperbaiki di `Doodle_Experiments.ipynb`.
     - Hasil E2-Hybrid dan kegagalan Exp G memberi wawasan kunci: fitur konteks global memang membantu diffusion, tetapi memakai dua model terpisah (ViT + Diffusion) tidak efisien — memicu perancangan satu model terpadu (**E3**).

---

## Sesi 4 — Arsitektur Terpadu E3, Ablation & Dual-Checkpoint Freezing (`Doodle_E3.ipynb`)
- **Tanggal Sesi:** 27/11/2026 – 28/11/2026
- **Target Modul:** `E3` (*Unified Structure-Aware Diffusion*, 916.722 parameter), training 4 epoch (48.572 step), `ablation_e3`, `freeze_e3`, `audit_frozen_e3`, `final_test_e3`, dan `final_showcase_e3`.
- **Tautan Sesi Chat:**
  - ChatGPT: https://chatgpt.com/share/6b0c2763-276c-83ec-946e-b2f1c1c1c418
  - Codex: https://chatgpt.com/s/cx_6b0c26a81df08191ac61c17f995e8e8e

### KRONOLOGI PROMPT & RESPONS:
1. **TAHAP INISIASI (Model E3 & Dual Release)**
   - **Prompt Kelompok:**
     > *"okee next aku mau coba eksperiment... kalau diliat dari matrix evaluasi sekarang yang paling unggul siapa ... secara visual rekonstruksi bagusan versi latest atau best? yauda dalam code nya nanti saat freezing model nampilih keduanya aja best dan latest tanpa harus pilih salah satu"*
   - **Alasan Khusus:** Menyatukan keunggulan CNN lokal, *Self-Attention* global (49 token 7×7), supervisi *stroke coverage* 14×14, dan denoiser diffusion 3 skala ke dalam **satu model terlatih dari nol**, serta mempertahankan `E3-Best` (*Clean & Precise*) dan `E3-Latest` (*Complete & Detailed*).
   - **Output Model:**
     - Training 4 epoch menghasilkan **E3-Best (step 42.501)** dengan skor validasi `0,774316` (Block 40% F1 `64,05%`, `gray_bg` `8,69%`) dan **E3-Latest (step 48.572)** dengan skor `0,773670` (Block 40% F1 `64,40%`, Seam F1 `93,03%`).
     - Uji *ablation*: bypass attention menurunkan F1 block sebesar `0,05857`, membuktikan kontribusi signifikan konteks global.
     - Final testing (`test`, `old_holdout`, `fresh`) konsisten di rentang `0,7716–0,7764`.

2. **TAHAP PENANGANAN EROR / DEBUGGING**
   - **Pesan Eror / Kendala:** Penentuan file checkpoint `Latest` tidak boleh mengasumsikan nama statis `latest.pt` karena mekanisme dua slot bergantian (`latest-0.pt` / `latest-1.pt`).
   - **Solusi Kelompok:** Codex menyusun resolusi `E3-Latest` berbasis `cursor.json` dengan verifikasi SHA-256 dan uji kesetaraan sampling (`audit_frozen_e3`) sebelum mengunci rilis final.

---

## Sesi 5 — Modularisasi Paket Python, Demo Interaktif Gradio & Kompilasi Dokumentasi
- **Tanggal Sesi:** 29/11/2026
- **Anggota Penanggung Jawab:** [Isi Nama & NIM Kamu]
- **Target Modul:** Paket modular `src/` (`config.py`, `dataset.py`, `model.py`, `diffusion.py`, `inference.py`), skrip `scripts/explore_dataset.py`, aplikasi demo `app.py`, serta kompilasi `LOG_INTERAKSI_LLM.md` dan `LAPORAN_PROYEK_OUTLINE.md`.
- **Tautan Sesi Chat:** [Sertakan tautan share link / ekspor chat sesi ini]

### KRONOLOGI PROMPT & RESPONS:
1. **TAHAP INISIASI**
   - **Prompt Kelompok:**
     > *"Jadi aku ada tugas project mata kuliah generative ai tugas kelompok dan temanku sudah memberikan progress file ini, selanjutnya ngapain dan kira kira bagian yang bisa kulanjutin yang mana ya ... pake yang ada dulu"*
   - **Alasan Khusus:** Seluruh kode E3 sebelumnya berada dalam satu notebook 50 sel dan belum memiliki antarmuka demo interaktif maupun dokumen Log Interaksi LLM terstruktur.
   - **Output Model:** Kode E3 dipecah ke modul Python bersih di `src/`, dilengkapi aplikasi demo Gradio (`app.py`) untuk menguji `E3-Best.pt` & `E3-Latest.pt` secara langsung (termasuk mode ablation dan upload gambar eksternal), serta dokumen laporan dan log LLM.

2. **TAHAP PENANGANAN EROR / DEBUGGING**
   - **Pesan Eror / Kendala:**
     - Pada awalnya hanya tersedia 3 file `.npy` mentah dan `Doodle_E3.ipynb` tanpa manifest `.npz` maupun checkpoint `.pt`, sehingga eksekusi notebook langsung akan gagal (`FileNotFoundError`).
     - Python global belum memiliki `torch`, `numpy`, `matplotlib`, dan `gradio`.
   - **Analisis & Solusi Kelompok:**
     - Dibuat `StandaloneDoodlesDataset` agar data `.npy` tetap bisa dieksplorasi tanpa `.npz`, serta `requirements.txt` untuk reproduksi environment.
     - Setelah paket `results/runs/E3/final/` (berisi `E3-Best.pt`, `E3-Latest.pt`, dan `final-metrics/`) serta kedua link chat ChatGPT & Codex diperoleh, seluruh dokumentasi dan metrik final berhasil disinkronkan secara utuh.
