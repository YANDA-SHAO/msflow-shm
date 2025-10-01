# models/pyramid_1d.py
import torch.nn as nn

class Down2_1D(nn.Module):
    def __init__(self): super().__init__(); self.pool = nn.AvgPool1d(2)
    def forward(self, x):  # (B,C,L)
        return self.pool(x)  # (B,C,L/2)