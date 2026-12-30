from torch import nn

ORIGINAL = ("fc", "cnn1", "cnn2")
PRETRAINED = ("efficientnet_b0", "convnext_tiny")


def build(name, pretrained=True):
    """The 2022 networks keep their layers, except for a 2-way output instead of 10."""
    if name == "fc":
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 224 * 224, 400), nn.ReLU(), nn.Linear(400, 2))
    if name == "cnn1":
        return nn.Sequential(
            nn.Conv2d(3, 6, 3), nn.Flatten(), nn.Linear(6 * 222 * 222, 400), nn.ReLU(), nn.Linear(400, 2)
        )
    if name == "cnn2":
        return nn.Sequential(
            nn.Conv2d(3, 6, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 54 * 54, 400), nn.ReLU(), nn.Linear(400, 2),
        )
    from torchvision import models

    weights = "IMAGENET1K_V1" if pretrained else None
    if name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=weights)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        return net
    if name == "convnext_tiny":
        net = models.convnext_tiny(weights=weights)
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, 2)
        return net
    raise ValueError(name)


def keras_init(net):
    for m in net.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
