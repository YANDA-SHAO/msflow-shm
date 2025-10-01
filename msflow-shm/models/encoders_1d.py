# models/encoders_1d.py
import torch, torch.nn as nn

class Time1DEncoder(nn.Module):
    """
    Input:  (B, S, T)
    Output:  (B, Ct, Lt)
    """
    def __init__(self, in_ch, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, base, 7, padding=3), nn.ReLU(),
            nn.Conv1d(base, base, 3, padding=1), nn.ReLU(),
            nn.AvgPool1d(2),                         # T -> T/2
            nn.Conv1d(base, base*2, 3, padding=1), nn.ReLU(),
            nn.AvgPool1d(2),                         # T -> T/4
            nn.Conv1d(base*2, base*4, 3, padding=1), nn.ReLU(),
        )
    def forward(self, x):   # x: (B,S,T)
        return self.net(x)  # (B, 4*base, T/4)

