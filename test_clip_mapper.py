import os
import numpy as np
import torch
import torch.nn as nn
import torchvision
import open_clip
from PIL import Image

import dnnlib, legacy
from training.triplane import TriPlaneGenerator
from camera_utils import FOV_to_intrinsics, LookAtPoseSampler
from torch_utils import misc

device = torch.device("cuda")

G_PATH = "checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl"
with dnnlib.util.open_url(G_PATH) as f:
    G_raw = legacy.load_network_pkl(f)["G_ema"].to(device)
G = TriPlaneGenerator(*G_raw.init_args, **G_raw.init_kwargs).eval().requires_grad_(False).to(device)
misc.copy_params_and_buffers(G_raw, G, require_all=True)
G.neural_rendering_resolution = G_raw.neural_rendering_resolution
G.rendering_kwargs = G_raw.rendering_kwargs
del G_raw

clip_model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
clip_model.eval().to(device)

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

ckpt = torch.load("work_dirs/clip_dataset/mapper.pt")
mapper = Mapper().to(device)
mapper.load_state_dict(ckpt["state_dict"])
mapper.eval()
feats_mean = ckpt["feats_mean"].to(device)
feats_std = ckpt["feats_std"].to(device)
ws_mean = ckpt["ws_mean"].to(device)
ws_std = ckpt["ws_std"].to(device)

def cam(yaw=0, pitch=0.2):
    intr = FOV_to_intrinsics(18.837, device=device)
    pivot = torch.tensor([0, 0, 0], device=device)
    c2w = LookAtPoseSampler.sample(np.pi/2 + np.deg2rad(yaw), np.pi/2 + np.deg2rad(pitch),
                                    pivot, radius=2.7, device=device)
    return torch.cat([c2w.reshape(-1, 16), intr.reshape(-1, 9)], dim=1)

@torch.no_grad()
def render(ws, c):
    return G.synthesis(ws, c, forward_full=True, generate_background=False, make_background_white=True)["image"]

out_dir = "work_dirs/clip_test"
os.makedirs(out_dir, exist_ok=True)

test_images = [
    "example/00367_mw.jpg",
    "example/01196_mw.jpg",
    "example/01254_mw.jpg",
    "example/01422_mw.jpg",
]

yaws = [-60, -20, 0, 20, 60]

for img_path in test_images:
    name = os.path.basename(img_path).replace("_mw.jpg", "")
    pil = Image.open(img_path).convert("RGB")
    clip_input = preprocess(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = clip_model.encode_image(clip_input).float()

    feat_norm = (feat - feats_mean) / feats_std
    ws_pred_norm = mapper(feat_norm)
    ws_pred = ws_pred_norm * ws_std + ws_mean

    imgs = [render(ws_pred, cam(y)) for y in yaws]
    grid = torch.cat(imgs, dim=0)
    torchvision.utils.save_image(
        grid, f"{out_dir}/{name}_predicted.jpg",
        normalize=True, value_range=(-1, 1), nrow=len(yaws)
    )
    print(f"Saved {name}_predicted.jpg")

print("Done")