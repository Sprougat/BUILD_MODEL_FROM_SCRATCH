from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch

CATEGORIES = ("cat", "fish", "house")
CLASS_TO_ID = {name: idx for idx, name in enumerate(CATEGORIES)}
CASES = (("random", 0.30), ("block", 0.40))
E_DIFFUSION_STEPS = 100
E_SAMPLE_STEPS = 25

ARCH = {
    "name": "E3-context-film-v1",
    "image": 28,
    "channels": [24, 48, 96],
    "heads": 4,
    "layers": 2,
    "classes": list(CATEGORIES),
    "diffusion_steps": E_DIFFUSION_STEPS,
    "sample_steps": E_SAMPLE_STEPS,
    "schedule": "cosine-s008-v1",
}


@dataclass(frozen=True)
class Settings:
    image_size: int = 28
    patch: int = 4
    seed: int = 42
    stroke_threshold: float = 0.10
    microbatch: int = 8
    effective: int = 32
    lr: float = 2e-4
    warmup: int = 500
    horizon: int = 4
    bf16: bool = False
    dice_weight: float = 0.025
    coverage_weight: float = 0.06


CFG = Settings()

INFERENCE = {
    "architecture": ARCH,
    "normalization": "uint8/255",
    "mask": "true-hidden",
    "candidate": 0,
    "seed": CFG.seed,
    "renderers": ["raw", "gate:.16"],
    "stroke_threshold": CFG.stroke_threshold,
}

WEIGHTS = {
    "f1": 0.25,
    "precision": 0.08,
    "recall": 0.08,
    "seam_f1": 0.20,
    "masked_ssim": 0.15,
    "fpr": 0.14,
    "gray_bg": 0.10,
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(value: int = CFG.seed) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
