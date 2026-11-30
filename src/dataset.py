import hashlib
import math
from pathlib import Path
from typing import Sequence
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CATEGORIES, CFG, CLASS_TO_ID, Settings, fingerprint


def unpatchify(tokens: torch.Tensor, patch_size: int) -> torch.Tensor:
    b, n, d = tokens.shape
    g = math.isqrt(n)
    if g * g != n or d % (patch_size * patch_size):
        raise ValueError("Dimensi token tidak dapat dibentuk menjadi gambar.")
    return (
        tokens.reshape(b, g, g, -1, patch_size, patch_size)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(b, -1, g * patch_size, g * patch_size)
    )


def make_mask(
    batch: int,
    c: Settings,
    ratio: float,
    kind: str = "random",
    ids: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    g = c.image_size // c.patch
    n = g * g
    if not 0 < ratio < 1 or n < 2 or kind not in ("random", "block"):
        raise ValueError("Rasio, grid, atau jenis mask tidak valid.")
    count = max(1, min(n - 1, round(n * ratio)))

    def sample(b: int, generator: torch.Generator | None, where: torch.device | str):
        if kind == "random":
            scores = torch.rand(b, n, generator=generator, device=where)
            chosen = scores.topk(count, largest=False).indices
            return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, chosen, True)

        width = math.ceil(math.sqrt(count))
        height = math.ceil(count / width)
        top = torch.randint(g - height + 1, (b, 1), generator=generator, device=where)
        left = torch.randint(g - width + 1, (b, 1), generator=generator, device=where)
        pos = torch.arange(n, device=where)
        y, x = pos // g - top, pos % g - left
        return (y >= 0) & (x >= 0) & (x < width) & (y * width + x < count)

    if ids is None:
        return sample(batch, None, device)
    if len(ids) != batch:
        raise ValueError("Jumlah identitas berbeda dari batch.")

    masks = []
    for sid in ids.tolist():
        key = f"{c.seed}/{sid}/{kind}/{ratio:.8f}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        masks.append(sample(1, torch.Generator().manual_seed(seed), torch.device("cpu")))
    return torch.cat(masks).to(device)


def pixel_mask(mask: torch.Tensor, c: Settings = CFG) -> torch.Tensor:
    return unpatchify(mask.unsqueeze(-1).expand(-1, -1, c.patch**2), c.patch)


def corrupt(original: torch.Tensor, mask: torch.Tensor, c: Settings = CFG) -> torch.Tensor:
    return original.masked_fill(pixel_mask(mask, c), 0)


def restore(visible: torch.Tensor, prediction: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return torch.where(hidden, prediction, visible)


def e_inputs(x: torch.Tensor, h: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1:] != (1, 28, 28) or h.shape != x.shape or h.dtype != torch.bool:
        raise ValueError("E3 membutuhkan gambar dan mask boolean [B, 1, 28, 28].")
    if (
        labels.dtype != torch.long
        or labels.shape != (len(x),)
        or labels.device != x.device
        or h.device != x.device
        or ((labels < 0) | (labels >= len(CLASS_TO_ID))).any()
    ):
        raise ValueError("Kategori atau device tidak valid untuk E3.")
    return (2 * x.float() - 1).masked_fill(h, 0)


def candidate_seeds(ids: Sequence[int], kind: str, candidate: int = 0) -> list[int]:
    return [
        int(fingerprint(["E-noise-v1", CFG.seed, int(sid), kind, candidate])[:15], 16)
        for sid in ids
    ]


def load_raw_arrays(raw_dir: Path) -> list[np.ndarray]:
    """Muat cat.npy, fish.npy, house.npy secara mmap tanpa memuat seluruh array ke RAM."""
    arrays = []
    for name in CATEGORIES:
        path = raw_dir / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"File dataset mentah tidak ditemukan: {path}")
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 2 or arr.shape[1] != 784 or arr.dtype != np.uint8:
            raise ValueError(f"Shape atau dtype tidak sesuai: {path} ({arr.shape}, {arr.dtype})")
        arrays.append(arr)
    return arrays


class StandaloneDoodlesDataset(Dataset):
    """Dataset standalone langsung dari cat.npy, fish.npy, house.npy tanpa memerlukan manifest .npz."""

    def __init__(self, raw_dir: Path, max_per_category: int | None = None, seed: int = CFG.seed):
        self.raw_arrays = load_raw_arrays(raw_dir)
        rng = np.random.default_rng(seed)
        rows = []
        for cat_id, arr in enumerate(self.raw_arrays):
            total = len(arr)
            if max_per_category is not None and max_per_category < total:
                picked = rng.choice(total, size=max_per_category, replace=False)
            else:
                picked = np.arange(total)
            for row in picked:
                rows.append((cat_id, int(row)))
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        cat, row = self.rows[idx]
        image = torch.from_numpy(self.raw_arrays[cat][row].astype(np.float32)).view(1, 28, 28) / 255.0
        sample_id = (cat << 32) + row
        return image, cat, sample_id
