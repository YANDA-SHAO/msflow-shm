# datasets/shm.py
import os, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class SHMWindows(Dataset):
    """
    返回窗口化的多传感器加速度段：
      x: (S, T_win) float32
      y: 0 或 1（0=healthy, 1=damaged）——若你先做纯无监督，把全 healthy=0 即可。
      path: 字符串标识
    """
    def __init__(self, root, conditions, split="train",
                 fs=100, win=400, hop=200, seed=1337, augment=False,
                 healthy_set=None, damaged_set=None):
        super().__init__()
        assert split in {"train", "val", "test"}
        self.root, self.split = root, split
        self.fs, self.win, self.hop = fs, win, hop
        self.augment = augment
        self.items = []

        rng = np.random.default_rng(seed)
        for cond in conditions:
            acc_path = os.path.join(root, f"Condition{cond}", "Acc.csv")
            df = pd.read_csv(acc_path)
            cols = [c.strip() for c in df.columns]
            if cols[0] != "TIME":
                df = df.rename(columns={df.columns[0]: "TIME"})
            X = df.iloc[:, 1:].to_numpy(dtype=np.float32).T  # (S, T)
            S, T = X.shape

            idxs, i = [], 0
            while i + win <= T:
                idxs.append((i, i + win))
                i += hop

            order = np.arange(len(idxs))
            rng.shuffle(order)
            n = len(order)
            n_tr, n_val = int(0.7*n), int(0.15*n)
            if split == "train": sel = order[:n_tr]
            elif split == "val": sel = order[n_tr:n_tr+n_val]
            else: sel = order[n_tr+n_val:]

            # 简单二分类标签（可选）：health/damage 划分
            if healthy_set is None: healthy_set = set(conditions)
            if damaged_set is None: damaged_set = set()
            label = 0 if cond in healthy_set else 1

            for j in sel:
                a, b = idxs[j]
                self.items.append((acc_path, a, b, label))

        random.shuffle(self.items)

    def __len__(self): return len(self.items)

    def _zscore_per_sensor(self, seg):
        mu = seg.mean(axis=1, keepdims=True)
        sd = seg.std(axis=1, keepdims=True)
        sd = np.where(sd < 1e-8, 1.0, sd)
        return (seg - mu) / sd

    def _augment(self, X):
        S, T = X.shape
        # 轻量增强
        if random.random() < 0.5:
            X = X + np.random.normal(0, 0.02, size=(S, T)).astype(np.float32)
        if random.random() < 0.5 and T > 10:
            k = np.random.randint(-5, 6)
            if k: X = np.roll(X, k, axis=1)
        if random.random() < 0.5:
            gains = (1. + np.random.uniform(-0.05, 0.05, size=(S, 1))).astype(np.float32)
            X = X * gains
        return X

    def __getitem__(self, idx):
        acc_path, a, b, label = self.items[idx]
        df = pd.read_csv(acc_path)
        if df.columns[0].strip() != "TIME":
            df = df.rename(columns={df.columns[0]: "TIME"})
        Xfull = df.iloc[:, 1:].to_numpy(dtype=np.float32).T  # (S,T)
        seg = Xfull[:, a:b]
        seg = self._zscore_per_sensor(seg)
        if self.augment and self.split == "train":
            seg = self._augment(seg)
        x = torch.from_numpy(seg)        # (S, T_win)
        y = torch.tensor(label).long()   # 0/1
        return x, y, f"{acc_path}[{a}:{b}]"

def build_shm_loaders(root, conditions, batch_size=32, num_workers=2,
                      fs=100, win=400, hop=200, healthy_conds=None, damaged_conds=None):
    train_ds = SHMWindows(root, conditions, split="train", fs=fs, win=win, hop=hop,
                          augment=True, healthy_set=set(healthy_conds or conditions), damaged_set=set(damaged_conds or []))
    val_ds   = SHMWindows(root, conditions, split="val",   fs=fs, win=win, hop=hop,
                          augment=False, healthy_set=set(healthy_conds or conditions), damaged_set=set(damaged_conds or []))
    test_ds  = SHMWindows(root, conditions, split="test",  fs=fs, win=win, hop=hop,
                          augment=False, healthy_set=set(healthy_conds or conditions), damaged_set=set(damaged_conds or []))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
