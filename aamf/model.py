import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Compact CIFAR-10 CNN with a 128-d embedding for the detectors."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.25)
        self.fc = nn.Linear(128, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return self.drop(self.pool(z).flatten(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embed(x))

    def forward_features(self, x: torch.Tensor):
        """Single pass returning (logits, embedding)."""
        e = self.embed(x)
        return self.fc(e), e

    def head(self, e: torch.Tensor) -> torch.Tensor:
        return self.fc(e)


class _BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class CifarResNet20(nn.Module):
    """CIFAR ResNet-20 (matches chenyaofo checkpoint layout)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, 16, 3, stride=1)
        self.layer2 = self._make_layer(16, 32, 3, stride=2)
        self.layer3 = self._make_layer(32, 64, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_planes, planes, blocks, stride):
        layers = [_BasicBlock(in_planes, planes, stride)]
        for _ in range(1, blocks):
            layers.append(_BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


class ResNet20Wrap(nn.Module):
    def __init__(self, net=None):
        super().__init__()
        self.net = net if net is not None else CifarResNet20()

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        n = self.net
        x = n.relu(n.bn1(n.conv1(x)))
        x = n.layer1(x)
        x = n.layer2(x)
        x = n.layer3(x)
        x = n.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_features(self, x: torch.Tensor):
        """Single forward pass returning (logits, 64-d embedding).

        The mid-semester runtime called ``model(x)`` and ``model.embed(x)``
        separately (two full passes); this computes both from one pass.
        """
        e = self.embed(x)
        return self.net.fc(e), e

    def head(self, e: torch.Tensor) -> torch.Tensor:
        return self.net.fc(e)


def load_resnet20(pretrained: bool = False) -> ResNet20Wrap:
    """Build the ResNet-20 skeleton. Weights come from the checkpoint file."""
    return ResNet20Wrap(CifarResNet20())


class ModelLoadError(RuntimeError):
    pass


def load_checkpoint(path, expected_arch=None):
    """Load a checkpoint dict, raising a clear error if it is missing/corrupt."""
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        raise ModelLoadError(f"checkpoint not found: {p}")
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as e:  # truncated / wrong format
        raise ModelLoadError(f"could not read checkpoint {p}: {e}") from e
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ModelLoadError(f"{p} is not an AAMF checkpoint (no state_dict)")
    arch = ckpt.get("arch", "smallcnn")
    if expected_arch and arch != expected_arch:
        raise ModelLoadError(f"{p}: expected arch {expected_arch}, found {arch}")
    try:
        model = build_model(arch, state_dict=ckpt["state_dict"])
    except RuntimeError as e:
        raise ModelLoadError(f"{p}: weights do not match arch {arch}: {e}") from e
    model.eval()
    return model, ckpt


def state_checksum(model: nn.Module) -> str:
    """SHA1 over the parameters — used to prove the monitor never mutates the model (NFR-S1)."""
    import hashlib

    h = hashlib.sha1()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def build_model(arch: str = "resnet20", state_dict=None):
    if arch == "resnet20":
        model = load_resnet20()
        if state_dict is not None:
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError:
                model.net.load_state_dict(state_dict, strict=True)
        return model
    model = SmallCNN()
    if state_dict is not None:
        model.load_state_dict(state_dict, strict=True)
    return model


def softmax_stats(logits: torch.Tensor):
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    logp = torch.clamp(probs, min=1e-12).log()
    entropy = -(probs * logp).sum(dim=1)
    return probs, pred, conf, entropy
