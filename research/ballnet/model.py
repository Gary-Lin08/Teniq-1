"""High-resolution ball heatmap network.

A slim HRNet that never leaves input resolution on its first branch, following the design
published in "Widely Applicable Strong Baseline for Sports Ball Detection and Tracking"
(Tarashima et al., BMVC 2023; reference code MIT, github.com/nttcom/WASB-SBDT):
stem at stride 1, one bottleneck, then three multi-resolution stages with branch widths
16/32/64/128, and a 1x1 head on the full-resolution branch.  Written from scratch here.
Three RGB frames in (9 channels), one heatmap logit map per frame out.
"""

import torch
from torch import nn
import torch.nn.functional as F


def conv_bn(inp, out, kernel=3, stride=1, relu=True):
    layers = [nn.Conv2d(inp, out, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(out)]
    if relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Basic(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.a = conv_bn(channels, channels)
        self.b = conv_bn(channels, channels, relu=False)

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class Bottleneck(nn.Module):
    def __init__(self, inp, planes):
        super().__init__()
        self.body = nn.Sequential(conv_bn(inp, planes, 1), conv_bn(planes, planes), conv_bn(planes, planes * 4, 1, relu=False))
        self.skip = conv_bn(inp, planes * 4, 1, relu=False)

    def forward(self, x):
        return F.relu(self.skip(x) + self.body(x), inplace=True)


class Stage(nn.Module):
    """Two basic blocks per branch, then every branch receives the sum of all branches."""

    def __init__(self, channels, blocks=2):
        super().__init__()
        self.branches = nn.ModuleList(nn.Sequential(*(Basic(c) for _ in range(blocks))) for c in channels)
        self.fuse = nn.ModuleList()
        for i, ci in enumerate(channels):
            row = nn.ModuleList()
            for j, cj in enumerate(channels):
                if j == i:
                    row.append(nn.Identity())
                elif j > i:  # coarser to finer: project, upsample in forward
                    row.append(conv_bn(cj, ci, 1, relu=False))
                else:  # finer to coarser: strided 3x3 convolutions
                    steps = [conv_bn(cj, cj, 3, 2) for _ in range(i - j - 1)]
                    row.append(nn.Sequential(*steps, conv_bn(cj, ci, 3, 2, relu=False)))
            self.fuse.append(row)

    def forward(self, xs):
        xs = [branch(x) for branch, x in zip(self.branches, xs)]
        out = []
        for i, row in enumerate(self.fuse):
            total = None
            for j, layer in enumerate(row):
                y = layer(xs[j])
                if j > i:
                    y = F.interpolate(y, size=xs[i].shape[-2:], mode="nearest")
                total = y if total is None else total + y
            out.append(F.relu(total, inplace=True))
        return out


class BallNet(nn.Module):
    def __init__(self, frames=3, widths=(16, 32, 64, 128), stem=64):
        super().__init__()
        self.frames = frames
        self.stem = nn.Sequential(conv_bn(3 * frames, stem), conv_bn(stem, stem), Bottleneck(stem, 32))
        self.grow = nn.ModuleList([conv_bn(128, widths[0])] + [
            conv_bn(128 if i == 1 else widths[i - 1], widths[i], 3, 2) for i in range(1, len(widths))])
        self.stages = nn.ModuleList(Stage(widths[:n]) for n in range(2, len(widths) + 1))
        self.head = nn.Conv2d(widths[0], frames, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        # The head starts as a small-weight "no ball" prior. Fan-out initialisation of a 3-channel 1x1 head
        # gives weights near 0.8, saturated logits at step 0 and a collapse to the empty heatmap.
        nn.init.normal_(self.head.weight, std=.01)
        nn.init.constant_(self.head.bias, -4.)

    def forward(self, x):
        x = self.stem(x)
        xs = [self.grow[0](x), self.grow[1](x)]
        for index, stage in enumerate(self.stages):
            xs = stage(xs)
            if index + 2 < len(self.grow):
                xs.append(self.grow[index + 2](xs[-1]))
        return self.head(xs[0])


def quality_focal_loss(logits, target, beta=2.):
    """|p - t|^beta * BCE(p, t), averaged over pixels (Li et al. 2020, as used for ball heatmaps)."""
    logits = logits.float()
    weight = (logits.sigmoid() - target).abs().pow(beta)
    return (weight * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).mean()


if __name__ == "__main__":
    net = BallNet()
    print(sum(p.numel() for p in net.parameters()) / 1e6, "M parameters")
    print(net(torch.zeros(1, 9, 288, 512)).shape)
