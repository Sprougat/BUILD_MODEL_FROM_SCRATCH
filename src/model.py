import math
import torch
from torch import nn
import torch.nn.functional as F

from .dataset import e_inputs


def cosine_schedule(steps: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    grid = torch.arange(steps + 1, dtype=torch.float64) / steps
    curve = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    beta = (1 - curve[1:] / curve[:-1]).clamp(1e-8, 0.999)
    return beta.float(), (1 - beta).cumprod(0).float()


def conv_block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


class ContextBlock(nn.Module):
    """Pre-norm Multi-Head Self-Attention (4 head) + FFN pada 49 token grid 7x7."""

    def __init__(self, width: int = 96):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x: torch.Tensor, attention: bool = True) -> torch.Tensor:
        if attention:
            b, n, c = x.shape
            q, k, v = (
                self.qkv(self.norm(x))
                .reshape(b, n, 3, 4, c // 4)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            weights = ((q @ k.transpose(-2, -1)) / math.sqrt(c // 4)).softmax(-1)
            x = x + self.proj((weights @ v).transpose(1, 2).reshape(b, n, c))
        return x + self.ff(x)


class ContextEncoder(nn.Module):
    """Mengekstrak fitur lokal 28x28, konteks 14x14, global 7x7, dan peta coverage 14x14."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv_block(2, 24), conv_block(24, 24))
        self.mid = conv_block(24, 48, stride=2)
        self.down = conv_block(48, 96, stride=2)
        self.position = nn.Parameter(torch.empty(1, 49, 96))
        nn.init.normal_(self.position, std=0.02)
        self.category = nn.Embedding(3, 96)
        self.blocks = nn.ModuleList([ContextBlock(), ContextBlock()])
        self.decode = conv_block(96 + 48, 32)
        self.coverage = nn.Conv2d(32, 1, kernel_size=1)

    def forward(
        self,
        damaged: torch.Tensor,
        h: torch.Tensor,
        labels: torch.Tensor,
        attention: bool = True,
    ):
        visible = e_inputs(damaged, h, labels)
        local = self.local(torch.cat((visible, h.float()), dim=1))
        mid = self.mid(local)
        x = (
            self.down(mid).flatten(2).transpose(1, 2)
            + self.position
            + self.category(labels)[:, None]
        )
        for block in self.blocks:
            x = block(x, attention)
        grid = x.transpose(1, 2).reshape(len(x), 96, 7, 7)
        context = self.decode(
            torch.cat((mid, F.interpolate(grid, scale_factor=2, mode="nearest")), dim=1)
        )
        return local, context, grid, self.coverage(context)


class TimeBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.first = conv_block(cin, cout)
        self.time = nn.Linear(96, cout)
        self.second = nn.Sequential(
            nn.GroupNorm(8, cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, kernel_size=3, padding=1),
        )
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, kernel_size=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.second(self.first(x) + self.time(t)[:, :, None, None])


class E3(nn.Module):
    """Unified Structure-Aware Diffusion (E3-context-film-v1, 916.722 parameter)."""

    def __init__(self):
        super().__init__()
        self.context = ContextEncoder()
        self.register_buffer("freq", torch.exp(-math.log(10000) * torch.arange(32) / 31))
        self.time = nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 96))
        self.input = conv_block(3, 32)
        self.high = TimeBlock(32, 32)
        self.mid = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.middle = TimeBlock(64, 64)
        self.down = nn.Conv2d(64, 96, kernel_size=4, stride=2, padding=1)
        self.affine = nn.Conv2d(96, 192, kernel_size=1)
        self.low = TimeBlock(96, 96)
        self.up14 = TimeBlock(96 + 64 + 32 + 1, 64)
        self.up28 = TimeBlock(64 + 32 + 24, 32)
        self.output = nn.Sequential(
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )
        beta, abar = cosine_schedule()
        self.register_buffer("beta", beta)
        self.register_buffer("abar", abar)

    def forward(
        self,
        state: torch.Tensor,
        visible: torch.Tensor,
        h: torch.Tensor,
        t: torch.Tensor,
        ctx,
        coverage: bool = True,
    ) -> torch.Tensor:
        local, mid, global_grid, logits = ctx
        phase = t.float()[:, None] * self.freq
        emb = self.time(torch.cat((phase.sin(), phase.cos()), dim=1))
        a = self.high(self.input(torch.cat((state, visible, h.float()), dim=1)), emb)
        b = self.middle(self.mid(a), emb)
        scale, shift = self.affine(global_grid).chunk(2, dim=1)
        low = self.low(self.down(b) * (1 + scale.tanh()) + shift, emb)
        prior = logits.sigmoid() if coverage else torch.full_like(logits, 0.5)
        up = lambda v: F.interpolate(v, scale_factor=2, mode="nearest")
        y = self.up14(torch.cat((up(low), b, mid, prior), dim=1), emb)
        return self.output(self.up28(torch.cat((up(y), a, local), dim=1), emb))
