import os, glob, argparse
import numpy as np
import torch, torchvision
import dnnlib, legacy
from training.triplane import TriPlaneGenerator
from camera_utils import FOV_to_intrinsics, LookAtPoseSampler
from torch_utils import misc


def load_G(path, device):
    with dnnlib.util.open_url(path) as f:
        G = legacy.load_network_pkl(f)["G_ema"].to(device)
    Gn = TriPlaneGenerator(*G.init_args, **G.init_kwargs).eval().requires_grad_(False).to(device)
    misc.copy_params_and_buffers(G, Gn, require_all=True)
    Gn.neural_rendering_resolution = G.neural_rendering_resolution
    Gn.rendering_kwargs = G.rendering_kwargs
    return Gn


def load_w(path, device):
    w = np.load(path)["w"]
    return torch.from_numpy(w if w.ndim == 3 else w[None]).float().to(device)


def cam(yaw=0, pitch=0.2, device="cuda"):
    intr = FOV_to_intrinsics(18.837, device=device)
    pivot = torch.tensor([0, 0, 0], device=device)
    c2w = LookAtPoseSampler.sample(np.pi / 2 + np.deg2rad(yaw), np.pi / 2 + np.deg2rad(pitch), pivot, radius=2.7,
                                   device=device)
    return torch.cat([c2w.reshape(-1, 16), intr.reshape(-1, 9)], dim=1)


@torch.no_grad()
def render(G, w, c):
    return G.synthesis(w, c, forward_full=True, generate_background=False, make_background_white=True)["image"]


def save_strip(imgs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torchvision.utils.save_image(torch.cat(imgs), path, normalize=True, value_range=(-1, 1), nrow=len(imgs))
    print(f"saved → {path}")

def make_masked_direction(d, layers):
    d_masked = torch.zeros_like(d)
    for l in layers:
        d_masked[:, l, :] = d[:, l, :]
    d_masked = d_masked / (d_masked.norm() + 1e-8)
    return d_masked


def interp(args, G, device):
    wa, wb = load_w(args.a, device), load_w(args.b, device)
    c = cam(device=device)
    ts = np.linspace(0, 1, args.steps)
    save_strip([render(G, (1 - t) * wa + t * wb, c) for t in ts], f"{args.out}/interp.jpg")


def edit(args, G, device):
    d = load_w(args.b, device) - load_w(args.a, device)

    d /= d.norm() + 1e-8

    if args.layers:
        layers = list(map(int, args.layers.split()))
        print(f"[INFO] Applying direction only to layers: {layers}")
        d = make_masked_direction(d, layers)

    np.savez(f"{args.out}/direction.npz", w=d.cpu().numpy())
    w = load_w(args.target, device)
    c = cam(device=device)
    alphas = list(map(float, args.alphas.split()))
    save_strip([render(G, w + a * d, c) for a in alphas], f"{args.out}/edit.jpg")


def pca(args, G, device):
    ws = torch.cat([load_w(f, device) for f in sorted(glob.glob(f"{args.latent_dir}/*.npz"))])
    N, L, D = ws.shape
    flat = ws.reshape(N, L * D)
    mean = flat.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(flat - mean, full_matrices=False)
    comps = Vh[:args.n_components].reshape(-1, L, D)
    mean_w = mean.reshape(1, L, D)
    c = cam(device=device)
    alphas = list(map(float, args.alphas.split()))
    for i in range(args.n_components):
        save_strip([render(G, mean_w + a * comps[i:i + 1], c) for a in alphas], f"{args.out}/pca_comp{i}.jpg")


def apply(args, G, device):
    d = load_w(args.direction, device)
    w = load_w(args.target, device)
    c = cam(device=device)
    alphas = list(map(float, args.alphas.split()))
    save_strip([render(G, w + a * d, c) for a in alphas], f"{args.out}/applied.jpg")


p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["interp", "edit", "pca", "apply"])
p.add_argument("--G", default="checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl")
p.add_argument("--a");
p.add_argument("--b")
p.add_argument("--target");
p.add_argument("--direction")
p.add_argument("--latent_dir", default="example")
p.add_argument("--steps", type=int, default=9)
p.add_argument("--n_components", type=int, default=5)
p.add_argument("--alphas", default="-2 -1 0 1 2")
p.add_argument("--layers",       default="",  help='Space-separated layer indices to apply direction to, e.g. "8 9 10 11 12 13". Empty = all layers.')
p.add_argument("--out", default="work_dirs/latent_edit")
args = p.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G = load_G(args.G, device)
{"interp": interp, "edit": edit, "pca": pca, "apply": apply}[args.mode](args, G, device)
