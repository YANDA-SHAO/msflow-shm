import torch, torch.nn as nn, torch.optim as optim
from datasets.shm import build_shm_loaders
from models.msflow_signal import MSFlowSignal

ROOT = "/home/jovyan/share/EPIMETHEUS-LOCAL/8TB-share/share/Yanda/YuanCheng_dataset"
CONDS_HEALTHY = list(range(1, 13))  # 先挑一半作“健康训练”
ALL_CONDS     = list(range(1, 25))

def train_one_epoch(model, loader, optimiz, device):
    model.train(); total=0
    for x, y, _ in loader:
        x = x.to(device)                       # (B,S,T)
        optimiz.zero_grad()
        L_global, _ = model(x)
        loss = -L_global.mean()                # 最大化似然 -> 最小化负对数似然
        loss.backward(); optimiz.step()
        total += loss.item()*x.size(0)
    return total/len(loader.dataset)

@torch.no_grad()
def eval_ll(model, loader, device):
    model.eval(); scores=[]
    for x, y, _ in loader:
        x = x.to(device)
        L_global, _ = model(x)
        scores += L_global.cpu().tolist()
    return scores

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_loader, val_loader, test_loader = build_shm_loaders(
        root=ROOT, conditions=ALL_CONDS, win=400, hop=200, batch_size=32,
        healthy_conds=CONDS_HEALTHY, damaged_conds=[]
    )
    # 读一个 batch 推断传感器数
    x0, _, _ = next(iter(train_loader))
    S = x0.shape[1]
    model = MSFlowSignal(in_sensors=S).to(device)
    optimiz = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        tr_loss = train_one_epoch(model, train_loader, optimiz, device)
        val_scores = eval_ll(model, val_loader, device)
        print(f"epoch {epoch:02d} | train NLL {tr_loss:.4f} | val LL mean {sum(val_scores)/len(val_scores):.3f}")

    # 简单阈值：基于训练/验证的 LL 选 τ
    val_scores = torch.tensor(val_scores)
    tau = val_scores.quantile(0.02).item()   # 2% 分位作下阈：低于它判异常
    print("τ =", tau)

    # 测试
    test_scores = eval_ll(model, test_loader, device)
    # 越小越异常 -> A = -(LL)
    # 这里先打印前几个分数
    print("test LL (前10):", test_scores[:10])

if __name__ == "__main__":
    main()
