"""Skrip eksplorasi statistik dataset QuickDraw (cat.npy, fish.npy, house.npy)
dan pembuatan gambar grid sampel untuk keperluan laporan & presentasi.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

CATEGORIES = ("cat", "fish", "house")


def inspect_dataset(raw_dir: Path, out_image: Path, samples_per_cat: int = 8, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CATEGORIES), samples_per_cat, figsize=(samples_per_cat * 1.4, 4.5))

    print(f"=== Statistik Dataset QuickDraw ({raw_dir}) ===")
    total_all = 0
    for row_idx, name in enumerate(CATEGORIES):
        path = raw_dir / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Tidak ditemukan: {path}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        n = len(arr)
        total_all += n
        sample_subset = arr[: min(5000, n)].astype(np.float32) / 255.0
        stroke_ratio = float((sample_subset > 0.10).mean())
        mean_intensity = float(sample_subset.mean())
        print(
            f"- {name:5s} | jumlah: {n:7,d} | shape: {arr.shape} | dtype: {arr.dtype} "
            f"| rerata intensitas: {mean_intensity:.4f} | rasio piksel stroke (>0.10): {stroke_ratio:.2%}"
        )

        picked = rng.choice(n, size=samples_per_cat, replace=False)
        for col_idx, idx in enumerate(picked):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr[idx].reshape(28, 28), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(f"{name}\n(n={n:,})", fontsize=9)
            ax.set_title(f"#{idx}", fontsize=7)

    print(f"Total seluruh kategori: {total_all:,d} gambar 28x28 grayscale.")
    fig.suptitle("Sampel Dataset QuickDraw (cat, fish, house · 28×28)", fontsize=11)
    fig.tight_layout()
    out_image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_image, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grid sampel disimpan ke: {out_image}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Eksplorasi dataset QuickDraw E3.")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=root / "data" / "raw" if (root / "data" / "raw" / "cat.npy").is_file() else root,
        help="Folder berisi cat.npy, fish.npy, house.npy",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/dataset_samples.png"),
        help="Path keluaran gambar grid sampel",
    )
    args = parser.parse_args()
    inspect_dataset(args.raw_dir, args.out)


if __name__ == "__main__":
    main()
