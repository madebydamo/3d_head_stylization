#!/usr/bin/env python3
"""
Improved CLIP evaluation script for 3D Head Stylization
- Crops upper half (stylized row)
- Computes both absolute and directional CLIP scores
- Good statistics for 100+ samples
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
# Change these to match your training prompts
PROMPTS = {
    "stylized_oil_eval":   "Portrait in oil painting style",
    "stylized_comic_eval": "Portrait in comic style",   # ← UPDATE THIS to your actual comic training prompt
}

FOLDERS = [
    "work_dirs/stylized_oil_eval",
    "work_dirs/stylized_comic_eval",
]

CLIP_MODEL = "ViT-B/32"   # You can change to "ViT-B/16" for slightly better accuracy
# ===========================================================

def load_clip():
    model, preprocess = clip.load(CLIP_MODEL, device=device)
    return model, preprocess

def get_image_features(img, model, preprocess):
    image_input = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(image_input)
        features = features / features.norm(dim=-1, keepdim=True)
    return features

def evaluate_folder(folder, prompt, model, preprocess):
    image_paths = sorted(glob.glob(os.path.join(folder, "eval_mv_*.jpg")))
    if not image_paths:
        print(f"No images found in {folder}")
        return None

    abs_scores = []
    dir_scores = []

    text = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    for path in tqdm(image_paths, desc=os.path.basename(folder)):
        try:
            img = Image.open(path).convert("RGB")
            w, h = img.size

            # Crop upper half = stylized
            stylized = img.crop((0, 0, w, h // 2))
            # Crop lower half = base (non-stylized)
            base = img.crop((0, h // 2, w, h))

            stylized_feat = get_image_features(stylized, model, preprocess)
            base_feat = get_image_features(base, model, preprocess)

            # Absolute CLIP score (stylized vs prompt)
            abs_sim = (100.0 * stylized_feat @ text_features.T).item()
            abs_scores.append(abs_sim)

            # Directional CLIP score (change from base → stylized aligned with text)
            delta = stylized_feat - base_feat
            dir_sim = (100.0 * delta @ text_features.T).item()
            dir_scores.append(dir_sim)

        except Exception as e:
            print(f"Error processing {path}: {e}")

    return {
        "n": len(abs_scores),
        "abs_mean": np.mean(abs_scores),
        "abs_std": np.std(abs_scores),
        "abs_median": np.median(abs_scores),
        "dir_mean": np.mean(dir_scores),
        "dir_std": np.std(dir_scores),
    }

if __name__ == "__main__":
    print(f"Using CLIP model: {CLIP_MODEL}")
    model, preprocess = load_clip()

    for folder in FOLDERS:
        if not os.path.exists(folder):
            print(f"Folder not found: {folder}")
            continue

        prompt = PROMPTS.get(os.path.basename(folder), "a portrait")
        stats = evaluate_folder(folder, prompt, model, preprocess)

        if stats:
            print(f"\n{'='*60}")
            print(f"Folder: {folder}")
            print(f"Prompt: \"{prompt}\"")
            print(f"Samples: {stats['n']}")
            print(f"\nAbsolute CLIP Score (stylized vs prompt):")
            print(f"  Mean:   {stats['abs_mean']:.2f} ± {stats['abs_std']:.2f}")
            print(f"  Median: {stats['abs_median']:.2f}")
            print(f"\nDirectional CLIP Score (stylized - base aligned with prompt):")
            print(f"  Mean:   {stats['dir_mean']:.2f} ± {stats['dir_std']:.2f}")
            print(f"{'='*60}\n")
