# Digital Human - Team 4: 3D Head Stylization
Everything below is **pre-configured and tested** on the ETH Student Cluster (April 2026).

## 1. Environment & GPU Setup (Tested Workflow)

```bash
# 1. Load proper cuda -> gcc gets automatically loaded too
module add cuda/11.8
module save default # saves as defaults, no need to redo this step on next sign in

# 2. Request GPU node (interactive for testing)
# Newer 5090er GPUs are not compatible with pytorch of this project. 2080 is best bet right now
srun --gpus 2080ti:1 --pty -A digital_human -t 60 bash --login

# 3. Navigate + activate (inside the allocated node)
cd /work/courses/digital_human/team4/projects/3d_head_stylization/
source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization

# 4. Verify (optional)
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 2. Project Structure

```

/work/courses/digital_human/team4/projects/3d_head_stylization/
├── 3d_head_stylization_ckpts/     # Your stylized models (already downloaded)
│   ├── joker.pth
│   ├── pixar.pth
│   ├── ...
├── checkpoints/                   # Base PanoHead generators
│   ├── ablation-trigridD-1-025000.pkl
│   ├── baseline-easy-khair-025000.pkl
│   └── easy-khair-180-gpc0.8-trans10-025000.pkl   ← Best base to use
├── ...
├── work_dirs/                     # ← Your generated images go here (gitignored)
├── infer_LD.py                    # ★ Main inference script (tested & working)
└── train_LD.py                    # Training script
```

**Note:** `legacy.py` and `camera_utils.py` live in the sibling `../PanoHead/` folder (they are copied on first use — see Troubleshooting).
I have no clue why they are not shipped with the original github repo. But i basically just copied over python files form ../PanoHead/
whenever i had import issues.

---

## 3. Running Inference (Stylization) — Copy-Paste & It Works

```bash
python infer_LD.py \
    --save_path "work_dirs/demo" \
    --G_ckpt_path checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
    --stylized_G_ckpt_path 3d_head_stylization_ckpts/pixar.pth \
    --latent_list_path "example" \
    --synth_sample_num 10
```

## 4. Training a New Style (What we will need to do, not tested)

```bash
python train_LD.py \
    --prompt "Portrait of a cyberpunk samurai" \
    --save_path "work_dirs/cyberpunk" \
    --G_ckpt_path checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
    --diff_ckpt_path /path/to/Realistic_Vision_V5.1_noVAE/ \
    --depth_path depth_anything_v2/depth_anything_v2_vitb.pth \
    --controlnet_edge_path /path/to/sd-controlnet-canny/ \
    --controlnet_depth_path /path/to/sd-controlnet-depth/
```

Training needs extra diffusion checkpoints (may require download). Use the `digital_human_jobs` allocation for longer runs.

---

## 5. Troubleshooting (Exactly What You Ran Into)

| Error                                      | Fix |
|--------------------------------------------|-----|
| `bash: ./miniforge3/bin/activate: No such file or directory` | Use full path: `source /work/courses/digital_human/team4/miniforge3/bin/activate` |
| `ModuleNotFoundError: No module named 'legacy'` | `cp ../PanoHead/legacy.py .` |
| `ModuleNotFoundError: No module named 'camera_utils'` | `cp ../PanoHead/camera_utils.py .` |
| `KeyError: 'triplane_size'`                | Use `easy-khair-180-gpc0.8-trans10-025000.pkl` (not the ablation one) |
| First-run plugin setup takes time          | Normal — it compiles CUDA kernels once |

**Always start with:**
```bash
source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization
```

## 6. Useful Links

- Job submission & resources: https://u.ethz.ch/28t8N
- Help: https://u.ethz.ch/VrPvt
- Full course docs: https://u.ethz.ch/QpXe7
- Original paper + code: https://github.com/three-bee/3d_head_stylization
