# DoodleRestore — Unified Structure-Aware Diffusion (E3) *From Scratch*

Repositori proyek kelompok mata kuliah **Generative AI (Vibe Coding Generative AI From Scratch)** untuk restorasi/inpainting sketsa doodle 28×28 (`cat`, `fish`, `house`) yang dilatih 100% dari nol.

## Struktur Repositori
```text
BUILD_MODEL_FROM_SCRATCH/
├── Doodle.ipynb                 # Eksperimen awal Mini-ViT (A–D) & Diffusion (E, E1, F, G)
├── Doodle_Experiments.ipynb     # Seri refinement E2 (E2-A, E2-B, E2-C, E2-Hybrid)
├── Doodle_E3.ipynb              # Model final E3 (Unified Structure-Aware Diffusion)
├── src/                         # Paket Python modular E3 (config, dataset, model, diffusion, inference)
├── scripts/
│   ├── explore_dataset.py       # Statistik & grid sampel dataset Quick, Draw!
│   └── verify_e3.py             # Verifikasi SHA-256 & uji inferensi E3-Best vs E3-Latest
├── docs/
│   ├── LOG_INTERAKSI_LLM.md     # Log interaksi LLM (Template Hal. 5 + link ChatGPT & Codex)
│   ├── LAPORAN_PROYEK_OUTLINE.md# Ringkasan laporan & tabel metrik final
│   ├── SLIDE_PRESENTASI.md      # Susunan slide & pembagian bicara 4 anggota
│   └── curves-48572.png         # Kurva training & validasi 4 epoch
├── runs/E3/final/d668a33f.../   # Paket rilis ganda frozen (E3-Best.pt, E3-Latest.pt, final-metrics)
├── app.py                       # Aplikasi demo interaktif (Gradio) dengan kanvas gambar live
├── requirements-freeze.txt      # Dependensi environment eksperimen notebook
└── requirements-demo.txt        # Dependensi ringkas untuk demo & verifikasi
```

## Cara Menjalankan Demo & Verifikasi

1. Buat virtual environment lokal dan instal dependensi:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-demo.txt
   ```
2. Verifikasi integritas SHA-256 & uji inferensi `E3-Best.pt` vs `E3-Latest.pt`:
   ```powershell
   python scripts/verify_e3.py
   ```
3. Jalankan aplikasi demo interaktif (Gradio):
   ```powershell
   python app.py
   ```
   Buka URL lokal yang tampil di terminal untuk mencoba **Eksplorasi Dataset**, **Kanvas Gambar Live**, dan **Upload Gambar & Mask Eksternal**.
