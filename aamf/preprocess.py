from io import BytesIO
from typing import Union

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from aamf.config import CIFAR_MEAN, CIFAR_STD

_to_tensor = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
)


def load_image(src: Union[bytes, str, Image.Image]) -> Image.Image:
    if isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(BytesIO(src))
    else:
        img = Image.open(src)
    return img.convert("RGB")


def to_tensor(src: Union[bytes, str, Image.Image]) -> torch.Tensor:
    img = load_image(src)
    return _to_tensor(img).unsqueeze(0)


def denormalize(t: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_MEAN, device=t.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=t.device).view(1, 3, 1, 1)
    return (t * std + mean).clamp(0, 1)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    x = denormalize(t.detach().cpu())[0]
    arr = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def tensor_to_data_url(t: torch.Tensor, size: int = 128) -> str:
    import base64

    im = tensor_to_pil(t).resize((size, size), Image.NEAREST)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def feature_squeeze(t: torch.Tensor, bits: int = 5) -> torch.Tensor:
    """Bit-depth reduction in pixel space, then re-normalize."""
    x = denormalize(t)
    levels = float(2**bits - 1)
    x = torch.round(x * levels) / levels
    mean = torch.tensor(CIFAR_MEAN, device=t.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=t.device).view(1, 3, 1, 1)
    return (x - mean) / std


def apply_drift(t: torch.Tensor, strength: float = 0.55) -> torch.Tensor:
    """Simulate covariate shift: colour / brightness push away from CIFAR-10."""
    x = denormalize(t)
    # strong magenta-green shift + gamma
    shift = torch.tensor([0.18, -0.12, 0.22], device=t.device).view(1, 3, 1, 1)
    x = (x + strength * shift).clamp(0, 1)
    x = x.pow(1.0 + 0.6 * strength)
    noise = torch.randn_like(x) * (0.04 * strength)
    x = (x + noise).clamp(0, 1)
    mean = torch.tensor(CIFAR_MEAN, device=t.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=t.device).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Pixel-space helpers used by the final pipeline (no normalisation: the
# pipeline normalises once, right before the single forward pass).
# ---------------------------------------------------------------------------
_to_pixels = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])


def to_pixels(src: Union[bytes, str, Image.Image]) -> torch.Tensor:
    """Image -> float pixels in [0,1], shape (1,3,32,32).  Raises ValueError on bad input."""
    try:
        img = load_image(src)
    except Exception as e:
        raise ValueError(f"could not decode image: {e}") from e
    return _to_pixels(img).unsqueeze(0)


def pixels_to_data_url(pix: torch.Tensor, size: int = 128) -> str:
    import base64

    arr = (pix[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr).resize((size, size), Image.NEAREST)
    buf = BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def colour_shift(pix: torch.Tensor, strength: float = 0.55, seed: int = 0) -> torch.Tensor:
    """Pixel-space version of the mid-semester ``apply_drift`` colour/gamma shift."""
    shift = torch.tensor([0.18, -0.12, 0.22]).view(1, 3, 1, 1)
    x = (pix + strength * shift).clamp(0, 1).pow(1.0 + 0.6 * strength)
    g = torch.Generator().manual_seed(seed)
    return (x + torch.randn(x.shape, generator=g) * (0.04 * strength)).clamp(0, 1)
