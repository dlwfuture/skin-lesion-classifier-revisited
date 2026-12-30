import copy
import random

import numpy as np
import torch
from torch import nn

from .metrics import report
from .models import ORIGINAL, build, keras_init

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment(x):
    """Skin has no up or down, so flips and quarter turns are safe."""
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
    # contiguous: a rotated view makes the convolutions about 10x slower
    x = torch.rot90(x, int(torch.randint(4, ())), (-2, -1)).contiguous()
    light = 1 + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.3
    return (x * light).clamp(0, 1)


class Scaler:
    def __init__(self, mean, std, device):
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)

    def __call__(self, x):
        return (x - self.mean) / self.std


@torch.no_grad()
def predict(net, scaler, images, device, batch=64, flips=False):
    net.eval()
    out = []
    for i in range(0, len(images), batch):
        x = images[i:i + batch].to(device).float() / 255
        views = [x, x.flip(-1), x.flip(-2), torch.rot90(x, 1, (-2, -1)).contiguous()] if flips else [x]
        with torch.autocast(device, enabled=device == "cuda"):
            probs = [net(scaler(v)).float().softmax(1)[:, 1] for v in views]
        out.append(torch.stack(probs).mean(0).cpu())
    return torch.cat(out).numpy()


def default_epochs(name):
    return 10 if name in ORIGINAL else 15


def fit(name, train, val, seed, device, epochs=None, batch=32, pretrained=True):
    """A new network every time. The best epoch is chosen on validation, never on test."""
    set_seed(seed)
    original = name in ORIGINAL
    epochs = epochs or default_epochs(name)
    images, labels = train
    net = build(name, pretrained)
    if original:
        keras_init(net)
        values = images.float() / 255
        scaler = Scaler([values.mean().item()], [values.std().item()], device)
        del values
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, eps=1e-7)
    else:
        scaler = Scaler(*IMAGENET, device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    net.to(device)
    steps = epochs * -(-len(images) // batch)
    schedule = None if original else torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-4, total_steps=steps, pct_start=0.15
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0 if original else 0.05)
    amp = torch.amp.GradScaler(device, enabled=device == "cuda")
    best, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        net.train()
        order, hits = torch.randperm(len(images)), 0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            x = images[idx].to(device).float() / 255
            y = labels[idx].to(device)
            if not original:
                x = augment(x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = net(scaler(x))
            loss = loss_fn(logits.float(), y)
            amp.scale(loss).backward()
            amp.step(optimizer)
            amp.update()
            if schedule:
                schedule.step()
            hits += (logits.argmax(1) == y).sum().item()
        result = report(val[1].numpy(), predict(net, scaler, val[0], device))
        history.append({"epoch": epoch, "train_accuracy": hits / len(images),
                        "val_accuracy": result["accuracy"], "val_auc": result["auc"]})
        if result["auc"] > best:
            best, best_state = result["auc"], copy.deepcopy({k: v.cpu() for k, v in net.state_dict().items()})
    net.load_state_dict(best_state)
    return net, scaler, history
