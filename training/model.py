"""二维 U-Net。每张切片独立输入，输出一个与输入同尺寸的前景 logit 图。"""

import torch
from torch import nn


def double_conv(in_channels, out_channels):
    """同一分辨率连续做两次卷积，padding=1 保持空间尺寸。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet2D(nn.Module):
    def __init__(self, in_channels=4, base=16):
        super().__init__()
        widths = [base * 2**i for i in range(4)]
        self.encoders = nn.ModuleList()
        for width in widths:
            self.encoders.append(double_conv(in_channels, width))
            in_channels = width
        self.pool = nn.MaxPool2d(2)
        self.bridge = double_conv(widths[-1], 2 * widths[-1])
        self.up = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(2 * width, width, 2, stride=2))
            self.decoders.append(double_conv(2 * width, width))
        # 直接输出 logits。BCEWithLogitsLoss 内部已经完成 sigmoid。
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -1.0)

    def forward(self, x):
        if x.shape[-1] % 16 or x.shape[-2] % 16:
            raise ValueError("经过 4 次下采样，输入高宽需要是 16 的倍数")
        skips = []
        for encode in self.encoders:
            x = encode(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, decode, skip in zip(self.up, self.decoders, reversed(skips)):
            # 跳跃连接把高分辨率的边界细节传给解码器。
            x = decode(torch.cat((up(x), skip), dim=1))
        return self.head(x)
