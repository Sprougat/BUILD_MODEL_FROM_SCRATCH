from pathlib import Path
from typing import Sequence
import hashlib
import numpy as np
from PIL import Image
import torch

from .config import CFG, CLASS_TO_ID, INFERENCE, fingerprint, get_device
from .dataset import restore
from .diffusion import render_pixels, sample_e3
from .model import E3


def load_e3(checkpoint_path: str | Path, device: torch.device | None = None) -> E3:
    """Memuat paket checkpoint E3 (E3-Best.pt / E3-Latest.pt / best-*.pt)."""
    target_device = get_device() if device is None else device
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "inference" in state and state["inference"] != INFERENCE:
        raise ValueError("Konfigurasi inferensi pada checkpoint tidak sesuai dengan E3.")
    model_weights = state["model"] if "model" in state else state
    net = E3()
    net.load_state_dict(model_weights, strict=True)
    return net.to(target_device).eval()


@torch.inference_mode()
def restore_tensor(
    net: E3,
    damaged: torch.Tensor,
    mask: torch.Tensor,
    category: str,
    seed: int = CFG.seed,
    renderer: str = "gate:.16",
    mode: str = "complete",
    return_trace: bool = False,
):
    device = next(net.parameters()).device
    damaged = damaged.to(device).masked_fill(mask.to(device), 0.0)
    mask = mask.to(device).bool()
    labels = torch.tensor([CLASS_TO_ID[category]], dtype=torch.long, device=device)
    digest = hashlib.sha256(
        damaged.cpu().numpy().tobytes() + mask.cpu().numpy().tobytes()
    ).hexdigest()
    sid = int(digest[:15], 16)
    seeds: Sequence[int] = [int(fingerprint(["E-noise-v1", seed, sid, "demo", 0])[:15], 16)]

    trace = {} if return_trace else None
    raw = sample_e3(net, damaged, mask, labels, seeds, mode=mode, trace=trace)
    out = restore(damaged, render_pixels(raw, renderer), mask)
    return (out, trace) if return_trace else out


def image_to_28x28_tensor(image: Image.Image) -> torch.Tensor:
    """Resize gambar ke 28x28 grayscale dengan nearest-neighbor sesuai protokol E3."""
    arr = np.array(image.convert("L").resize((28, 28), Image.Resampling.NEAREST), dtype=np.float32)
    return torch.from_numpy(arr)[None, None] / 255.0
