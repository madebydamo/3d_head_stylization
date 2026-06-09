#!/usr/bin/env python3
import os
import glob
from PIL import Image
import torch
import clip
from tqdm import tqdm
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def get_clip_score(image_path, prompt, crop_top_half=True):
    text = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    img = Image.open(image_path).convert("RGB")
    if crop_top_half:
        w, h = img.size
        img = img.crop((0, 0, w, h // 2))   # top = stylized part

    image_input = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)

    similarity = (100.0 * image_features @ text_features.T).item()
    return similarity

if __name__ == "__main__":
    # === EDIT THESE PROMPTS TO MATCH WHAT YOU USED DURING TRAINING ===
    prompts = {
        "stylized_oil_examples":  "Portrait in oil painting style",
        "stylized_oil_main":      "Portrait in oil painting style",
        "stylized_comic_examples": "Portrait in comic style",           # <-- change if you used something else
        "stylized_comic_main":    "Portrait in comic style",
    }

    base_dir = "work_dirs"

    for folder_name, prompt in prompts.items():
        folder = os.path.join(base_dir, folder_name)
        images = sorted(glob.glob(os.path.join(folder, "eval_mv_*.jpg")))
        if not images:
            print(f"No images found in {folder}")
            continue

        scores = []
        for img_path in tqdm(images, desc=folder_name):
            try:
                score = get_clip_score(img_path, prompt)
                scores.append(score)
            except Exception as e:
                print(f"Error on {img_path}: {e}")

        if scores:
            print(f"\n{folder_name}")
            print(f"  CLIP Score: {np.mean(scores):.2f} ± {np.std(scores):.2f} (n={len(scores)})")
