# test_shm_loader.py
import torch
from datasets.shm import build_shm_loaders
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # 把项目根加到路径
from datasets.shm import build_shm_loaders

if __name__ == "__main__":
    root = "/home/jovyan/share/EPIMETHEUS-LOCAL/8TB-share/share/Yanda/YuanCheng_dataset"
    all_conds = list(range(1, 25))
    healthy_conds = list(range(1, 13))   # 假设前12个是健康工况

    train_loader, val_loader, test_loader = build_shm_loaders(
        root=root,
        conditions=all_conds,
        batch_size=8,
        fs=100, win=400, hop=200,
        healthy_conds=healthy_conds,
        damaged_conds=[c for c in all_conds if c not in healthy_conds]
    )

    print("train size:", len(train_loader.dataset))
    print("val size:", len(val_loader.dataset))
    print("test size:", len(test_loader.dataset))

    # 抽一个 batch 看形状
    x, y, path = next(iter(train_loader))
    print("x shape:", x.shape)   # (B, S, T_win)
    print("y:", y)
    print("path example:", path[0])
