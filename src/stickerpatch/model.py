import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_channels: int = 32):
        super().__init__()
        encoder_widths = [base_channels * 2**level for level in range(4)]
        bottleneck_width = base_channels * 2**4

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.encoder_blocks = nn.ModuleList()
        previous_width = in_channels
        for width in encoder_widths:
            self.encoder_blocks.append(ConvBlock(previous_width, width))
            previous_width = width

        self.bottleneck = ConvBlock(encoder_widths[-1], bottleneck_width)

        self.upsamplers = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        previous_width = bottleneck_width
        for width in reversed(encoder_widths):
            self.upsamplers.append(
                nn.ConvTranspose2d(previous_width, width, kernel_size=2, stride=2)
            )
            self.decoder_blocks.append(ConvBlock(2 * width, width))
            previous_width = width

        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_features = []
        for block in self.encoder_blocks:
            x = block(x)
            skip_features.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for upsampler, block, skip in zip(
            self.upsamplers, self.decoder_blocks, reversed(skip_features)
        ):
            x = upsampler(x)
            x = block(torch.cat([skip, x], dim=1))

        return self.head(x) 
