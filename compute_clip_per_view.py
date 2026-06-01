#!/usr/bin/env python3
"""
Per-View CLIP Evaluation for 3D Head Stylization
- Splits the 2x5 composite into individual views
- Computes Absolute + Directional CLIP per view
- Much more statistically robust (500 samples)
"""

import os
import glob
from PIL import Image
import torch
import clip
from tqdm import tqdm
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

# ====================== CONFIGURATION ======================
PROMPTS = {
    "stylized_oil_eval":   "Portrait in oil painting style",
    "stylized_comic_eval": "Portrait in comic style",   # Update if needed
}

FOLDERS = [
    "work_dirs/stylized_oil_eval",
    "work_dirs/stylized_comic_eval",
]

CLIP_MODEL = "ViT-B/32"
NUM_VIEWS = 5
# ===========================================================

def load_clip():
    model, preprocess = clip.load(CLIP_MODEL, device=device)
    return model, preprocess

def get_features(img, model, preprocess):
    image_input = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(image_input)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat

def evaluate_per_view(folder, prompt, model, preprocess):
    image_paths = sorted(glob.glob(os.path.join(folder, "eval_mv_*.jpg")))
    if not image_paths:
        return None

    all_abs = []
    all_dir = []
    per_angle_abs = [[] for _ in range(NUM_VIEWS)]
    per_angle_dir = [[] for _ in range(NUM_VIEWS)]

    text = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_feat = model.encode_text(text)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

    for path in tqdm(image_paths, desc=os.path.basename(folder)):
        img = Image.open(path).convert("RGB")
        w, h = img.size
        view_width = w // NUM_VIEWS

        # Top half = stylized, Bottom half = base
        stylized_half = img.crop((0, 0, w, h // 2))
        base_half = img.crop((0, h // 2, w, h))

        for v in range(NUM_VIEWS):
            left = v * view_width
            right = (v + 1) * view_width

            # Crop individual views
            styl_view = stylized_half.crop((left, 0, right, h // 2))
            base_view = base_half.crop((left, 0, right, h // 2))

            styl_feat = get_features(styl_view, model, preprocess)
            base_feat = get_features(base_view, model, preprocess)

            # Absolute CLIP
            abs_score = (100.0 * styl_feat @ text_feat.T).item()
            all_abs.append(abs_score)
            per_angle_abs[v].append(abs_score)

            # Directional CLIP
            delta = styl_feat - base_feat
            dir_score = (100.0 * delta @ text_feat.T).item()
            all_dir.append(dir_score)
            per_angle_dir[v].append(dir_score)

    return {
        "n_images": len(image_paths),
        "n_views": len(all_abs),
        "abs_mean": np.mean(all_abs),
        "abs_std": np.std(all_abs),
        "abs_median": np.median(all_abs),
        "dir_mean": np.mean(all_dir),
        "dir_std": np.std(all_dir),
        "per_angle_abs": [np.mean(a) for a in per_angle_abs],
        "per_angle_dir": [np.mean(d) for d in per_angle_dir],
    }

if __name__ == "__main__":
    print(f"Using CLIP model: {CLIP_MODEL} | Views per image: {NUM_VIEWS}")
    model, preprocess = load_clip()

    for folder in FOLDERS:
        if not os.path.exists(folder):
            print(f"Skipping missing folder: {folder}")
            continue

        prompt = PROMPTS.get(os.path.basename(folder), "a portrait")
        stats = evaluate_per_view(folder, prompt, model, preprocess)

        if stats:
            print(f"\n{'='*70}")
            print(f"Folder: {folder}")
            print(f"Prompt: \"{prompt}\"")
            print(f"Images: {stats['n_images']} | Total views evaluated: {stats['n_views']}")
            print(f"\n--- Overall (all views) ---")
            print(f"Absolute CLIP:   {stats['abs_mean']:.2f} ± {stats['abs_std']:.2f}  (median: {stats['abs_median']:.2f})")
            print(f"Directional CLIP:{stats['dir_mean']:.2f} ± {stats['dir_std']:.2f}")

            print(f"\n--- Per Viewing Angle (Absolute CLIP) ---")
            for i, score in enumerate(stats['per_angle_abs']):
                print(f"  View {i} (left→right): {score:.2f}")

            print(f"\n--- Per Viewing Angle (Directional CLIP) ---")
            for i, score in enumerate(stats['per_angle_dir']):
                print(f"  View {i} (left→right): {score:.2f}")
            print(f"{'='*70}\n")
