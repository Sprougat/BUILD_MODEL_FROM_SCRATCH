"""Skrip verifikasi otomatis rilis ganda E3-Best.pt & E3-Latest.pt:
1. Memverifikasi SHA-256 checkpoint terhadap checkpoints/frozen.json.
2. Memuat kedua model dan memeriksa jumlah parameter (916.722).
3. Menjalankan inferensi nyata pada sampel cat, fish, house (Block 40%)
   dan menyimpan hasil perbandingan ke docs/demo_verification.png.
"""

import argparse
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES, CFG, CLASS_TO_ID, file_hash, get_device
from src.dataset import load_raw_arrays, make_mask, pixel_mask
from src.inference import load_e3, restore_tensor


def verify_and_render(raw_dir: Path, ckpt_dir: Path, out_image: Path) -> None:
    device = get_device()
    print(f"Device: {device}")

    frozen_path = ckpt_dir / "frozen.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(f"frozen.json tidak ditemukan di {ckpt_dir}")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))

    models = {}
    for role, fname in (("E3-Best", "E3-Best.pt"), ("E3-Latest", "E3-Latest.pt")):
        path = ckpt_dir / fname
        actual_sha = file_hash(path)
        expected_sha = frozen["files"][fname]
        assert actual_sha == expected_sha, f"SHA-256 {fname} tidak cocok!"
        net = load_e3(path, device=device)
        n_params = sum(p.numel() for p in net.parameters())
        assert n_params == 916722, f"Jumlah parameter {role} tidak sesuai: {n_params}"
        print(f"[OK] {role:9s} | SHA-256 valid | params: {n_params:,}")
        models[role] = net

    arrays = load_raw_arrays(raw_dir)
    fig, axes = plt.subplots(len(CATEGORIES), 4, figsize=(8.5, 6.2))
    titles = ("Original", "Masked (Block 40%)", "E3-Best (gate:.16)", "E3-Latest (gate:.16)")

    for row_idx, cat in enumerate(CATEGORIES):
        cat_id = CLASS_TO_ID[cat]
        x = torch.from_numpy(arrays[cat_id][0].astype("float32")).view(1, 1, 28, 28) / 255.0
        sid = torch.tensor([(cat_id << 32) + 0], dtype=torch.long)
        h = pixel_mask(make_mask(1, CFG, ratio=0.40, kind="block", ids=sid), CFG)
        damaged = x.masked_fill(h, 0.0)

        out_best = restore_tensor(models["E3-Best"], damaged, h, category=cat, renderer="gate:.16")
        out_latest = restore_tensor(models["E3-Latest"], damaged, h, category=cat, renderer="gate:.16")

        for col_idx, img in enumerate((x, damaged, out_best, out_latest)):
            ax = axes[row_idx, col_idx]
            ax.imshow(img[0, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=9)
        axes[row_idx, 0].set_ylabel(cat, fontsize=10)

    fig.suptitle("Verifikasi Inferensi Modular E3-Best vs E3-Latest (Block 40%)", fontsize=11)
    fig.tight_layout()
    out_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_image, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Gambar perbandingan disimpan ke: {out_image}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifikasi checkpoint dan inferensi E3.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "raw" if (ROOT / "data" / "raw" / "cat.npy").is_file() else ROOT,
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=ROOT / "runs" / "E3" / "final" / "d668a33f372e9450b1a9614389b6286afa199660ba7dff1569c446aaae260b1a",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo_verification.png")
    args = parser.parse_args()
    verify_and_render(args.raw_dir, args.ckpt_dir, args.out)


if __name__ == "__main__":
    main()
