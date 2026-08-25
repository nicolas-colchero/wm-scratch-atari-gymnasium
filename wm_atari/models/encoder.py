"""ConvEncoder: 64x64x3 frame -> flat embedding. Standard Dreamer-style conv stack: 4 layers,
kernel=4, stride=2, no padding, channel depths depth*(1,2,4,8) -- for a 64x64 input and depth=32
this lands exactly on a 2x2x256 = 1024-dim flat output (matches config.embed_dim)."""

import torch.nn as nn


class ConvEncoder(nn.Module):
    def __init__(self, depth=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, depth, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(depth, depth * 2, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(depth * 2, depth * 4, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(depth * 4, depth * 8, kernel_size=4, stride=2),
            nn.ReLU(),
        )

    def forward(self, image):
        """image: [B,3,64,64] in [-0.5, 0.5] -> [B, depth*8*2*2] (1024 for depth=32)."""
        x = self.net(image)
        return x.flatten(start_dim=1)
