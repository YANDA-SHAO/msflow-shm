import torch, torch.nn as nn
from models.encoders_1d import Time1DEncoder
from models.pyramid_1d import Down2_1D
from models.flow_1dvec import VecFlow

class MSFlowSignal(nn.Module):
    def __init__(self, in_sensors, base=32):
        super().__init__()
        self.encoder = Time1DEncoder(in_sensors, base=base)
        self.down2   = Down2_1D()
        # 两层金字塔通道数
        self.Ct = base*4
        self.flow_high = VecFlow(self.Ct)   # 对 E_(.,1)
        self.flow_low  = VecFlow(self.Ct)   # 对 E_(.,2)

    def _loglik_map(self, E):  # E: (B,C,L)
        B, C, L = E.shape
        Z = E.permute(0,2,1).reshape(B*L, C)    # (B*L, C)
        ll = self.flow_high(Z) if L == E.shape[-1] else self.flow_low(Z)  # 由外部控制
        return ll.view(B, L)                    # 每个时间位置一个 loglik

    def forward(self, x):  # x: (B,S,T)
        E1 = self.encoder(x)           # (B,Ct,T/4)
        E2 = self.down2(E1)            # (B,Ct,T/8)
        # 高分辨率
        B, C, L1 = E1.shape
        ll1 = VecFlow(self.Ct)(E1.permute(0,2,1).reshape(B*L1, C)).view(B, L1)
        # 低分辨率
        B, C, L2 = E2.shape
        ll2 = VecFlow(self.Ct)(E2.permute(0,2,1).reshape(B*L2, C)).view(B, L2)

        # 融合为一个窗口分数（简单平均其均值）
        L1_mean = ll1.mean(dim=1)      # (B,)
        L2_mean = ll2.mean(dim=1)      # (B,)
        L_global = 0.5*(L1_mean + L2_mean)
        # 输出 also 返回逐位置图，便于可视化
        return L_global, {'hi': ll1, 'lo': ll2}
