"""ConvDecoder: [h_t, z_t] -> reconstructed 64x64x3 frame. Mirrors ConvEncoder's Dreamer-style
stack exactly in reverse (kernel/stride chosen so 1x1 -> 64x64 lands exactly): a Linear projects
the state into a 1024-dim vector reshaped to [depth*8, 1, 1], then 4 transposed convs
(kernel 5,5,6,6, stride 2) upsample it to 64x64x3."""

import torch.nn as nn


class ConvDecoder(nn.Module):
    def __init__(self, state_dim, depth=32):
        super().__init__()
        self.depth = depth
        self.fc = nn.Linear(state_dim, depth * 8)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(depth * 8, depth * 4, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(depth * 4, depth * 2, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(depth * 2, depth, kernel_size=6, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(depth, 3, kernel_size=6, stride=2),
        )

    def forward(self, state):
        """state: [B, deter_dim+stoch_flat_dim] -> reconstructed image [B,3,64,64] (raw, no activation
        -- trained against images in [-0.5, 0.5] with MSE, so no sigmoid/tanh squashing)."""
        x = self.fc(state).view(-1, self.depth * 8, 1, 1)
        return self.net(x)
