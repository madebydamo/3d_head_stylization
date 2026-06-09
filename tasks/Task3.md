# Task 3: Training a New Style (Work In Progress)

**Date:** May 2026  
**Team:** Digital Human - Team 4  
**Goal:** Train a new stylized 3D head generator (e.g. "oil painting style", "werewolf", "cyberpunk samurai") using the latent distillation (LD) pipeline in `train_LD.py`.

---

## 1. Environment & GPU Setup (Tested)

```bash
# Login node
module add cuda/11.8
module save default

# Request interactive GPU node (2080 Ti is currently the only reliable option)
srun --gpus 2080ti:1 --pty -A digital_human -t 60 bash --login

# Inside the allocated node
cd /work/courses/digital_human/team4/projects/3d_head_stylization/
source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization_1   # recommended (has cuda-toolkit 11.8)

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_HOME=$CONDA_PREFIX
export CUDA_PATH=$CONDA_PREFIX
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
```

**Note:** Multiple attempts to allocate 2× GPUs or different models (1080 Ti, GB10, RTX 5060 Ti) failed due to `Invalid generic resource (gres) specification` or PyTorch incompatibility (sm_120 not supported).

---

## 2. Model Downloads (Completed)

All required models were successfully downloaded via `huggingface-cli` (~75 GB total in team storage):

```bash
mkdir -p models

# 1. ControlNet Canny
huggingface-cli download lllyasviel/sd-controlnet-canny \
  --local-dir models/sd-controlnet-canny --local-dir-use-symlinks False

# 2. ControlNet Depth
huggingface-cli download lllyasviel/sd-controlnet-depth \
  --local-dir models/sd-controlnet-depth --local-dir-use-symlinks False

# 3. Realistic Vision V5.1 (no VAE)
huggingface-cli download SG161222/Realistic_Vision_V5.1_noVAE \
  --local-dir models/Realistic_Vision_V5.1_noVAE --local-dir-use-symlinks False

# 4. Depth Anything V2 (ViT-B)
huggingface-cli download depth-anything/Depth-Anything-V2-Base \
  depth_anything_v2_vitb.pth --local-dir models --local-dir-use-symlinks False
```

**Result:** `models/` contains:
- `sd-controlnet-canny/`
- `sd-controlnet-depth/`
- `Realistic_Vision_V5.1_noVAE/`
- `depth_anything_v2_vitb.pth`

---

## 3. Missing Dependencies (Fixed)

```bash
pip install lpips
pip install -U huggingface_hub
```

Also applied cluster-specific fixes (numpy compatibility in other repos, but not needed here).

---

## 4. How to Start Training

```bash
python train_LD.py \
    --prompt "Portrait in oil painting style" \
    --save_path "work_dirs/train_oil_painting" \
    --diff_ckpt_path models/Realistic_Vision_V5.1_noVAE \
    --controlnet_edge_path models/sd-controlnet-canny \
    --controlnet_depth_path models/sd-controlnet-depth \
    --depth_path models/depth_anything_v2_vitb.pth \
    --G_ckpt_path checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
    --total_it 10000 \
    --bs 1
```

**Default / Recommended flags** (from code & experiments):
- `--base_weight 0.75 --mirror_weight 0.25`
- `--lpips_base_weight 0.05`
- `--use_lowrank 1 --lowrank_k 4`
- `--enable_ldis 1 --enable_grad_masking 1`
- Logging every 100 iters (images) / 250 iters (ckpt)

**Output structure** (created automatically):
```
work_dirs/train_oil_painting/
├── sv_0000.jpg ...          # single-view progress images
├── gridControl_*.jpg
├── gridTweedie_*.jpg
├── G_0250.pth, G_0500.pth, ...
├── train_LD.py (copy)
└── args_log_train.txt
```

---

## 5. What's Working ✅

- Full environment activation and CUDA 11.8 setup
- All Hugging Face model downloads (completed without errors)
- `lpips` installation and LPIPS loss initialization
- PyTorch CUDA plugins compile successfully (`bias_act_plugin`, `upfirdn2d_plugin`)
- Coach class initialization (ControlNets, DepthAnythingV2, generator loading)
- Argument parsing and logging
- First few lines of training loop start (progress bar appears)

---

## 6. What's NOT Working ❌ (Current Blockers)

### Primary Issue: CUDA Out of Memory (OOM) on 2080 Ti

**Error trace** (consistent across runs):
```
RuntimeError: CUDA out of memory. Tried to allocate 72.00 MiB 
(GPU 0; 10.57 GiB total capacity; 9.44 GiB already allocated; 
6.06 MiB free; 9.54 GiB reserved in total by PyTorch)
```

**Occurs at:**
- `get_batch()` → `self.G.synthesis(...)` (first forward pass)
- Inside `training/networks_stylegan2.py` (upsample2d or bias_act)

**Attempts that failed to resolve it:**
- `PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"`
- `PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:32"`
- `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"` (option not recognized in this PyTorch 1.11)
- Running with `--bs 1` (already minimal)
- Disabling mirror / grid features (still OOM before training loop)

**GPU allocation problems:**
- `--gpus 2080ti:2`, `--gres=gpu:1080ti:2`, etc. → `Invalid generic resource (gres) specification`
- Newer GPUs (RTX 5060 Ti sm_120, GB10) → PyTorch kernel image not available or incompatible architecture warning

---

