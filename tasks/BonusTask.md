# Bonus Task: CLIP-Conditioned Generation (BalanceHead-inspired)

This bonus task adapts an idea from BalanceHead to PanoHead. We replace camera-view conditioning with a view-invariant semantic feature extracted via CLIP. 

## 1. Environment Setup

Same as the main project, but with one extra dependency:

```bash

# Standard setup

module add cuda/11.8

srun --gpus 2080ti:1 --pty -A digital_human -t 60 bash --login

source /work/courses/digital_human/team4/miniforge3/bin/activate

conda activate head_stylization

cd /work/courses/digital_human/team4/projects/3d_head_stylization/


# Install OpenCLIP

pip install open_clip_torch

```

Verify the install:

```bash

python -c "import open_clip; print('open_clip ok')"

```

## 2. Files

Three scripts placed in the project root:

| Script | Purpose |



| `make_clip_dataset.py` | Generate 500 paired (CLIP feature, W+ latent) examples |

| `train_clip_mapper.py` | Train a 3-layer MLP to map CLIP features → W+ latents |

| `test_clip_mapper.py` | Test the trained mapper on real face images |


## 3. Step-by-Step Reproduction


### Step 1 — Generate the training dataset


```bash

python make_clip_dataset.py

```

This samples 500 random W+ latents from PanoHead's mapping network, renders each from a frontal viewpoint, and extracts the CLIP feature of each rendered face. Output: `work_dirs/clip_dataset/dataset.npz` containing:

- `ws`: array of shape `(500, 14, 512)` — the W+ latents

- `feats`: array of shape `(500, 512)` — the CLIP features

### Step 2 — Train the mapper

```bash

python train_clip_mapper.py

```

Trains a 3-layer MLP with MSE loss for 200 epochs. Saves to `work_dirs/clip_dataset/mapper.pt` along with the mean/std normalisation statistics.

### Step 3 — Test on faces

```bash

python test_clip_mapper.py

```

Loads each face from `example/`, extracts its CLIP feature, runs the mapper to predict a W+ latent, and renders the predicted latent from five viewpoints. Output strips are saved to `work_dirs/clip_test/`.
