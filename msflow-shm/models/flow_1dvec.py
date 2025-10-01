import torch, torch.nn as nn
import FrEIA.framework as Ff
import FrEIA.modules as Fm

def _subnet_fc(in_ch, out_ch):
    return nn.Sequential(nn.Linear(in_ch, 128), nn.ReLU(),
                         nn.Linear(128, out_ch))

class VecFlow(nn.Module):
    """
    对通道维度 C 做条件独立的向量流（耦合块堆叠）
    输入:  z_in  (N, C)  # N = B*L
    输出:  log_prob 以及 z_out
    """
    def __init__(self, C, K=6):
        super().__init__()
        inp = Ff.InputNode(C, name='in')
        nodes = [inp]
        for k in range(K):
            nodes.append(Ff.Node(nodes[-1], Fm.GLOWCouplingBlock,
                                 {'subnet_constructor': _subnet_fc, 'clamp': 2.0},
                                 name=f'cb{k}'))
            nodes.append(Ff.Node(nodes[-1], Fm.PermuteRandom, {'seed': 1337+k}, name=f'perm{k}'))
        out = Ff.OutputNode(nodes[-1], name='out')
        self.net = Ff.ReversibleGraphNet([inp]+nodes[1:]+[out], verbose=False)

    def forward(self, Z):  # (N,C)
        z, log_jac = self.net(Z, jac=True)      # to base
        # 标准高斯基分布
        log_pz = -0.5*(z**2 + torch.log(torch.tensor(2*3.14159265, device=Z.device))).sum(dim=1)
        return log_pz + log_jac