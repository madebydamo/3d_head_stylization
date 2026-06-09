import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

device = torch.device("cuda")

data = np.load("work_dirs/clip_dataset/dataset.npz")
ws = torch.from_numpy(data["ws"]).float().to(device)
feats = torch.from_numpy(data["feats"]).float().to(device)
print(f"Loaded: W+ {ws.shape}, CLIP {feats.shape}")

feats_mean = feats.mean(dim=0, keepdim=True)
feats_std = feats.std(dim=0, keepdim=True) + 1e-8
feats_norm = (feats - feats_mean) / feats_std

ws_mean = ws.mean(dim=0, keepdim=True)
ws_std = ws.std(dim=0, keepdim=True) + 1e-8
ws_norm = (ws - ws_mean) / ws_std

class Mapper(nn.Module):
    def __init__(self, in_dim=512, hidden=1024, out_dim=14*512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.2),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x).view(-1, 14, 512)

mapper = Mapper().to(device)
optim = torch.optim.Adam(mapper.parameters(), lr=1e-4)

bs = 32
n_split = int(0.9 * len(ws))
train_x, val_x = feats_norm[:n_split], feats_norm[n_split:]
train_y, val_y = ws_norm[:n_split], ws_norm[n_split:]

loader = DataLoader(TensorDataset(train_x, train_y), batch_size=bs, shuffle=True)

for epoch in range(200):
    mapper.train()
    total_loss = 0
    for x, y in loader:
        pred = mapper(x)
        loss = ((pred - y) ** 2).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        total_loss += loss.item()

    mapper.eval()
    with torch.no_grad():
        val_pred = mapper(val_x)
        val_loss = ((val_pred - val_y) ** 2).mean().item()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: train {total_loss/len(loader):.4f}, val {val_loss:.4f}")

torch.save({
    "state_dict": mapper.state_dict(),
    "feats_mean": feats_mean.cpu(),
    "feats_std": feats_std.cpu(),
    "ws_mean": ws_mean.cpu(),
    "ws_std": ws_std.cpu(),
}, "work_dirs/clip_dataset/mapper.pt")
print("Saved mapper.pt")