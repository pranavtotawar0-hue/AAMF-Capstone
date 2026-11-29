"""Adversarial and non-adversarial input generators (evaluation instrument only).

All functions work in *pixel space* (float tensors in [0, 1], NCHW) and take a
model that expects *normalised* input; normalisation is applied internally so
the perturbation budget ``eps`` is an L-infinity distance in pixel intensity
(eps = 8/255 means 8 grey levels).  Every output is clipped to [0, 1], so each
perturbed input is a realisable image.

Nothing here is imported by the serving runtime's decision path or by the
calibration code (NFR-S4; checked by tests/test_integrity.py).

Attacks
-------
* ``fgsm``      – one signed-gradient step (Goodfellow et al., 2015).
* ``pgd``       – L-inf PGD, random start, projection each step (Madry et al., 2018).
* ``deepfool``  – minimal L2 perturbation to the nearest boundary
                  (Moosavi-Dezfooli et al., 2016).  Used as the *unseen* family:
                  the fusion rule is chosen on FGSM/PGD only.
* ``pgd`` with ``detector_loss`` – adaptive, detector-aware attack.

Controls (Hendrycks & Dietterich, 2019 parameters for CIFAR-10-C, re-implemented
here because the CIFAR-10-C archive is not reachable from the build host):
gaussian_noise, shot_noise, gaussian_blur, contrast, brightness, jpeg, pixelate.
"""
from __future__ import annotations

import io
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from aamf.data import normalize


def _logits(model, pix: torch.Tensor) -> torch.Tensor:
    return model(normalize(pix))


def fgsm(model, pix: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    pix = pix.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(_logits(model, pix), y)
    (grad,) = torch.autograd.grad(loss, pix)
    return (pix + eps * grad.sign()).clamp(0, 1).detach()


def pgd(
    model,
    pix: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int = 10,
    alpha: Optional[float] = None,
    random_start: bool = True,
    detector_loss: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    lam: float = 0.0,
    generator: Optional[torch.Generator] = None,
    loss: str = "ce",
    kappa: float = 5.0,
) -> torch.Tensor:
    """L-infinity PGD.

    If ``detector_loss`` is given the attacker maximises
    ``CE(model(x), y) - lam * detector_loss(x, logits)`` per sample, i.e. it
    tries to stay misclassified *and* look clean to the monitor (adaptive attack).

    ``loss="margin"`` uses the Carlini-Wagner hinge ``min(max_{j!=y} z_j - z_y, kappa)``
    instead of cross-entropy: once the input is misclassified with margin kappa
    the classification term stops pulling and the whole step budget goes to
    detector evasion (Carlini & Wagner, 2017, "Adversarial examples are not
    easily detected").
    """
    alpha = alpha if alpha is not None else eps / 4
    x0 = pix.detach()
    if random_start:
        noise = torch.empty_like(x0).uniform_(-eps, eps, generator=generator)
        x = (x0 + noise).clamp(0, 1)
    else:
        x = x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        logits = _logits(model, x)
        if loss == "margin":
            zy = logits.gather(1, y.view(-1, 1)).squeeze(1)
            other = logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), float("-inf")).max(1).values
            obj = torch.clamp(other - zy, max=kappa)
        else:
            obj = F.cross_entropy(logits, y, reduction="none")
        if detector_loss is not None and lam > 0:
            obj = obj - lam * detector_loss(x, logits)
        (grad,) = torch.autograd.grad(obj.sum(), x)
        x = x.detach() + alpha * grad.sign()
        x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)
    return x.detach()


def deepfool(
    model,
    pix: torch.Tensor,
    num_classes: int = 10,
    overshoot: float = 0.02,
    max_iter: int = 50,
) -> torch.Tensor:
    """Batched DeepFool (L2).  Returns perturbed pixels; samples stop once flipped."""
    x0 = pix.detach()
    with torch.no_grad():
        orig = _logits(model, x0).argmax(1)
    r_tot = torch.zeros_like(x0)
    active = torch.ones(len(x0), dtype=torch.bool)
    for _ in range(max_iter):
        if not active.any():
            break
        idx = active.nonzero().squeeze(1)
        x = (x0[idx] + (1 + overshoot) * r_tot[idx]).clamp(0, 1).requires_grad_(True)
        logits = _logits(model, x)
        k_now = logits.argmax(1)
        still = k_now == orig[idx]
        if not still.any():
            active[idx] = False
            break
        # gradients of every logit w.r.t. input: (C, B, 3, 32, 32)
        grads = []
        for c in range(num_classes):
            (g,) = torch.autograd.grad(logits[:, c].sum(), x, retain_graph=c < num_classes - 1)
            grads.append(g)
        grads = torch.stack(grads)  # C,B,...
        b = torch.arange(len(idx))
        f = logits.detach()
        g_orig = grads[orig[idx], b]  # B,...
        f_orig = f[b, orig[idx]]
        w = grads - g_orig.unsqueeze(0)                    # C,B,...
        fd = (f - f_orig.unsqueeze(1)).T                   # C,B
        wn = w.flatten(2).norm(dim=2) + 1e-8               # C,B
        ratio = fd.abs() / wn
        ratio[orig[idx], b] = float("inf")
        l = ratio.argmin(0)                                # B
        r_i = (ratio[l, b] + 1e-4).view(-1, 1, 1, 1) * w[l, b] / wn[l, b].view(-1, 1, 1, 1)
        upd = still
        r_tot[idx[upd]] = r_tot[idx[upd]] + r_i[upd].detach()
        active[idx[~still]] = False
    return (x0 + (1 + overshoot) * r_tot).clamp(0, 1).detach()


# ---------------------------------------------------------------- controls
def gaussian_noise(pix: torch.Tensor, sigma: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    return (pix + sigma * torch.randn(pix.shape, generator=generator)).clamp(0, 1)


_SEV = {
    "gaussian_noise": [0.04, 0.06, 0.08, 0.09, 0.10],
    "shot_noise": [500, 250, 100, 75, 50],
    "gaussian_blur": [0.4, 0.6, 0.7, 0.8, 1.0],
    "contrast": [0.75, 0.5, 0.4, 0.3, 0.15],
    "brightness": [0.05, 0.1, 0.15, 0.2, 0.3],
    "jpeg": [80, 65, 58, 50, 40],
    "pixelate": [0.95, 0.9, 0.85, 0.75, 0.65],
}
CORRUPTIONS = list(_SEV)


def _blur(pix: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma + 0.5))
    t = torch.arange(-r, r + 1, dtype=pix.dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    c = pix.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    out = F.conv2d(F.pad(pix, (r, r, 0, 0), mode="reflect"), kx, groups=c)
    return F.conv2d(F.pad(out, (0, 0, r, r), mode="reflect"), ky, groups=c)


def corrupt(pix: torch.Tensor, name: str, severity: int, seed: int = 0) -> torch.Tensor:
    """Apply a common corruption at severity 1..5."""
    if name not in _SEV or not 1 <= severity <= 5:
        raise ValueError(f"unknown corruption {name}/{severity}")
    c = _SEV[name][severity - 1]
    g = torch.Generator().manual_seed(seed)
    if name == "gaussian_noise":
        out = pix + c * torch.randn(pix.shape, generator=g)
    elif name == "shot_noise":
        out = torch.poisson(pix * c, generator=g) / c
    elif name == "gaussian_blur":
        out = _blur(pix, c)
    elif name == "contrast":
        m = pix.mean(dim=(1, 2, 3), keepdim=True)
        out = (pix - m) * c + m
    elif name == "brightness":
        from skimage.color import hsv2rgb, rgb2hsv

        arr = pix.permute(0, 2, 3, 1).numpy()
        hsv = rgb2hsv(arr)
        hsv[..., 2] = np.clip(hsv[..., 2] + c, 0, 1)
        out = torch.from_numpy(hsv2rgb(hsv)).permute(0, 3, 1, 2).float()
    elif name == "jpeg":
        from PIL import Image

        outs = []
        for img in (pix.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, "JPEG", quality=int(c))
            outs.append(np.asarray(Image.open(buf)))
        out = torch.from_numpy(np.stack(outs)).permute(0, 3, 1, 2).float() / 255
    else:  # pixelate
        s = int(32 * c)
        out = F.interpolate(F.interpolate(pix, size=(s, s), mode="area"), size=(32, 32), mode="nearest")
    return out.clamp(0, 1)


def linf(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(1).abs().max(1).values


def l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).flatten(1).norm(dim=1)
