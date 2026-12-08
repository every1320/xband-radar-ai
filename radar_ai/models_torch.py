"""PyTorch model definitions (training only) and NumPy weight export."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ detection
DET_SPEC = [(1, 8, 1), (8, 16, 1), (16, 16, 2), (16, 16, 4), (16, 16, 8), (16, 8, 1)]


class DetNet(nn.Module):
    """Fully-convolutional RD-map detector (dilated CNN, receptive field 35x35).

    Circular padding along Doppler (the FFT axis wraps), edge padding along range.
    Works on any map size; trained on 64 x 128 crops, applied to 64 x 512 maps.
    """

    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(i, o, 3, dilation=d) for i, o, d in DET_SPEC])
        self.dils = [d for _, _, d in DET_SPEC]
        self.out = nn.Conv2d(DET_SPEC[-1][1], 1, 1)

    def forward(self, x):
        for conv, d in zip(self.convs, self.dils):
            x = F.pad(x, (0, 0, d, d), mode="circular")
            x = F.pad(x, (d, d, 0, 0), mode="replicate")
            x = F.relu(conv(x))
        return self.out(x)[:, 0]

    def export(self, path):
        z = {f"w{i}": c.weight.detach().numpy() for i, c in enumerate(self.convs)}
        z.update({f"b{i}": c.bias.detach().numpy() for i, c in enumerate(self.convs)})
        z.update(wo=self.out.weight.detach().numpy(), bo=self.out.bias.detach().numpy(),
                 dils=np.array(self.dils))
        np.savez_compressed(path, **z)


# ------------------------------------------------------------------------ DOA
class DoaNet(nn.Module):
    """MLP mapping one 32-channel snapshot (outer-product features) to an on-grid spatial spectrum."""

    def __init__(self, n_in=1024, n_out=481, hidden=(768, 768, 512)):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.lins = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])

    def forward(self, x):
        for i, l in enumerate(self.lins):
            x = l(x)
            if i < len(self.lins) - 1:
                x = F.relu(x)
        return x

    def export(self, path, grid):
        z = {f"w{i}": l.weight.detach().numpy() for i, l in enumerate(self.lins)}
        z.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(self.lins)})
        np.savez_compressed(path, n_layers=len(self.lins), grid=grid, **z)


# ---------------------------------------------------------------- classifier
class ClsNet(nn.Module):
    """Small CNN on a 2-channel (wide + zoom) micro-Doppler image plus body speed."""

    def __init__(self, n_classes=4, ch=(2, 16, 32, 64)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(a, b, 3, padding=1) for a, b in zip(ch[:-1], ch[1:])])
        self.drop = nn.Dropout(0.3)
        self.f1 = nn.Linear(ch[-1] * 4 + 1, 64)
        self.f2 = nn.Linear(64, n_classes)

    def forward(self, img, speed):
        x = img
        for c in self.convs:
            x = F.max_pool2d(F.relu(c(x)), 2)
        x = F.adaptive_avg_pool2d(x, 2).flatten(1)
        x = torch.cat([x, speed[:, None]], 1)
        return self.f2(self.drop(F.relu(self.f1(x))))

    def export(self, path, classes, speed_scale):
        z = {f"cw{i}": c.weight.detach().numpy() for i, c in enumerate(self.convs)}
        z.update({f"cb{i}": c.bias.detach().numpy() for i, c in enumerate(self.convs)})
        z.update(f1w=self.f1.weight.detach().numpy(), f1b=self.f1.bias.detach().numpy(),
                 f2w=self.f2.weight.detach().numpy(), f2b=self.f2.bias.detach().numpy(),
                 n_conv=len(self.convs), classes=np.array(classes), speed_scale=speed_scale)
        np.savez_compressed(path, **z)
