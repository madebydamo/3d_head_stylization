import os
import numpy as np
import torch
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

def front_cam():
    intr = FOV_to_intrinsics(18.837, device=device)
    pivot = torch.tensor([0, 0, 0], device=device)
    c2w = LookAtPoseSampler.sample(np.pi/2, np.pi/2 + np.deg2rad(0.2),
                                    pivot, radius=2.7, device=device)
    return torch.cat([c2w.reshape(-1, 16), intr.reshape(-1, 9)], dim=1)

c_front = front_cam()

N = 500
out_dir = "work_dirs/clip_dataset"
os.makedirs(out_dir, exist_ok=True)

ws_all = []
feats_all = []

for i in range(N):
    z = torch.randn(1, G.z_dim, device=device)
    ws = G.mapping(z, c_front, truncation_psi=0.7, truncation_cutoff=14)

    with torch.no_grad():
        img = G.synthesis(ws, c_front, forward_full=True,
                          generate_background=False,
                          make_background_white=True)["image"]

    img_norm = (img.clamp(-1, 1) + 1) / 2
    img_np = (img_norm[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    pil = Image.fromarray(img_np)
    clip_input = preprocess(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = clip_model.encode_image(clip_input)

    ws_all.append(ws.cpu().numpy())
    feats_all.append(feat.cpu().numpy())

    if i % 50 == 0:
        print(f"{i}/{N}")

ws_all = np.concatenate(ws_all, axis=0)
feats_all = np.concatenate(feats_all, axis=0)

np.savez(f"{out_dir}/dataset.npz", ws=ws_all, feats=feats_all)
print(f"Saved → {out_dir}/dataset.npz")
print(f"W+ shape: {ws_all.shape}, CLIP shape: {feats_all.shape}")