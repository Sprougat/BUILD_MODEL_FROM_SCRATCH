from typing import Callable, Sequence
import numpy as np
import torch
import torch.nn.functional as F

from .config import CFG, E_SAMPLE_STEPS
from .dataset import e_inputs, restore
from .model import E3


def render_pixels(p: torch.Tensor, policy: str = "gate:.16") -> torch.Tensor:
    if policy == "raw":
        return p
    if policy == "gate:.16":
        return p.masked_fill(p < 0.16, 0.0)
    raise ValueError(f"Renderer tidak dikenal: {policy}")


def objective(
    net: E3,
    x: torch.Tensor,
    h: torch.Tensor,
    y: torch.Tensor,
    amp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L = L_noise + 0.025 * L_dice + 0.06 * L_coverage."""
    damaged = x.masked_fill(h, 0)
    visible = e_inputs(damaged, h, y)
    t = torch.randint(100, (len(x),), device=x.device)
    eps = torch.randn_like(x)
    a = net.abar[t, None, None, None]
    noisy = torch.where(h, a.sqrt() * (2 * x - 1) + (1 - a).sqrt() * eps, visible)

    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        ctx = net.context(damaged, h, y)
        pred = net(noisy, visible, h, t, ctx)

    pred = pred.float()
    noise = ((pred - eps).square() * h).sum() / h.sum().clamp_min(1)
    gold = (x > CFG.stroke_threshold).float()
    estimate = 0.5 * (1 + (noisy - (1 - a).sqrt() * pred) / a.clamp_min(0.25).sqrt())
    prob = torch.sigmoid((estimate - CFG.stroke_threshold) / 0.04) * h
    gold_masked = gold * h
    dims = (1, 2, 3)
    dice = 1 - (2 * (prob * gold_masked).sum(dims) + 1) / (
        prob.sum(dims) + gold_masked.sum(dims) + 1
    )
    dice = (dice * ((a.flatten() - 0.25) / 0.75).clamp_min(0)).mean()

    target = F.avg_pool2d(gold, 2)
    cells = F.avg_pool2d(h.float(), 2)
    ce = F.binary_cross_entropy_with_logits(ctx[-1].float(), target, reduction="none")
    coverage = (ce * cells).sum() / cells.sum().clamp_min(1)

    total = noise + CFG.dice_weight * dice + CFG.coverage_weight * coverage
    if not torch.isfinite(total):
        raise FloatingPointError("Loss E3 tidak finite.")
    return total, torch.stack((total, noise, dice, coverage)).detach()


@torch.inference_mode()
def sample_ddim(
    net: E3,
    damaged: torch.Tensor,
    h: torch.Tensor,
    labels: torch.Tensor,
    seeds: Sequence[int],
    denoise: Callable | None = None,
    trace: dict | None = None,
    sample_steps: int = E_SAMPLE_STEPS,
) -> torch.Tensor:
    net.eval()
    visible = e_inputs(damaged, h, labels)
    generators = [torch.Generator(device=damaged.device).manual_seed(int(s)) for s in seeds]
    noise = torch.stack(
        [torch.randn(damaged.shape[1:], device=damaged.device, generator=g) for g in generators]
    )
    state = torch.where(h, noise, visible)
    grid = np.linspace(len(net.beta) - 1, 0, sample_steps).round().astype(int).tolist()

    for i, j in zip(grid, grid[1:] + [-1]):
        t = torch.full((len(state),), i, device=state.device, dtype=torch.long)
        eps = (net if denoise is None else denoise)(state, visible, h, t, labels).float()
        a = net.abar[i]
        clean = ((state - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        if j < 0:
            previous = clean
        else:
            aj = net.abar[j]
            direction = (state - a.sqrt() * clean) / (1 - a).sqrt()
            previous = aj.sqrt() * clean + (1 - aj).sqrt() * direction
        if trace is not None and i in (grid[0], grid[len(grid) // 2], 0):
            trace[i] = restore(damaged, (clean + 1) * 0.5, h).detach().cpu()
        state = torch.where(h, previous, visible)

    out = restore(damaged, (state + 1) * 0.5, h)
    if not torch.isfinite(out).all() or not torch.equal(out[~h], damaged[~h]):
        raise FloatingPointError("Komposit DDIM tidak valid.")
    return out


@torch.inference_mode()
def sample_e3(
    net: E3,
    damaged: torch.Tensor,
    h: torch.Tensor,
    labels: torch.Tensor,
    seeds: Sequence[int],
    mode: str = "complete",
    trace: dict | None = None,
) -> torch.Tensor:
    if mode not in ("complete", "no_attention", "neutral_coverage"):
        raise ValueError(f"Mode sampling tidak dikenal: {mode}")
    net.eval()
    ctx = net.context(damaged.masked_fill(h, 0), h, labels, attention=mode != "no_attention")
    if trace is not None:
        trace["coverage"] = F.interpolate(
            ctx[-1].sigmoid(), scale_factor=2, mode="nearest"
        ).cpu()

    def denoise(state, visible, mask, t, y):
        return net(state, visible, mask, t, ctx, coverage=mode != "neutral_coverage")

    return sample_ddim(net, damaged.masked_fill(h, 0), h, labels, seeds, denoise, trace)
