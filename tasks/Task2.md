# Task 2: Latent Space Interpolation and Editing Vectors

In this subtask we explore PanoHead's W+ latent space by interpolating between identities, discover principal axes of variation with PCA, and compute expression editing vectors from PTIembedded face images.
The code of this subtask is in the script `latent_editing.py`.

---

## 3.1 Context, the W+ Latent Space

PanoHead uses the W+ latent space from StyleGAN2. Every face is represented as a tensor of shape `[1, 14, 512]` — 14 style layers × 512 dimensions. The 14 layers correspond to different levels of detail. This layered structure is what makes selective editing possible.

---

## 3.2 Setup

```bash
# Request GPU node with correct CUDA version
module add cuda/11.8
srun --gpus 2080ti:1 --pty -A digital_human -t 60 bash --login

# Activate environment
source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization

# Navigate to project
cd /work/courses/digital_human/team4/projects/3d_head_stylization/
```

---

## 3.3 Identity Interpolation

Linear interpolation between two W+ latents:

```
w_interp = (1 - t) * w_a + t * w_b,   t ∈ [0, 1]
```

```bash
python latent_editing.py --mode interp \
    --a example/00367_ws.npz \
    --b example/01196_ws.npz \
    --steps 9 \
    --out /work/courses/digital_human/team4/projects/outputs/task3/interp
```

---

## 3.4 PCA Over the Latent Collection

All example latents are stacked into a matrix, mean-centred, and SVD is applied. The right singular vectors are the principal components.

```bash
python latent_editing.py --mode pca \
    --latent_dir example \
    --n_components 3 \
    --out /work/courses/digital_human/team4/projects/outputs/task3/pca
```

One strip per component shows what changes as you move along each axis from the mean face.

---

## 3.5 Expression Editing Vector

An editing direction is computed as the normalised difference between two W+ embeddings of the same person with different expressions:

```
direction = (w_smile - w_neutral) / ||w_smile - w_neutral||
w_edited  = w_target + α * direction
```

### 3.5.1 Obtaining the PTI Embeddings

Two photos of the same person were generated: one neutral, one smiling. Camera parameters were extracted using 3DDFA_V2 (see below), and PTI was run on each photo separately.

**Extracting camera parameters with 3DDFA_V2:**

```bash
cd /work/courses/digital_human/team4/projects/PanoHead/
git clone https://github.com/cleardusk/3DDFA_V2.git
cd 3DDFA_V2

# 1. Build
pip install Cython
sh ./build.sh
pip install opencv-python dlib pyyaml onnxruntime onnx

# 2. Download landmarks model
wget https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2

# 3. Copy cropping scripts
cp ../3DDFA_V2_cropping/recrop_images.py .
cp ../3DDFA_V2_cropping/dlib_kps.py .
cp -r ../3DDFA_V2_cropping/test .

# 4. Put photos in test/original/
cp /path/to/neutral.jpg test/original/
cp /path/to/smile.jpg test/original/

# 5. Extract keypoints
python dlib_kps.py

# 6. Get camera poses and crop images
python recrop_images.py -i data.pkl -j dataset.json --mode cpu
```

All of this is now set up in this repo. To try with other photos, continue from step4 onwards.

Note: There were some numpy compatibility fixes that I made since 3DDFA_V2 was written for an older numpy version:
- `bfm/bfm.py`: replace `np.long` with `np.int64`
- `FaceBoxes/utils/nms/cpu_nms.pyx`: replace `np.int_t` with `np.intp_t` and cast `scores.argsort()` with `.astype(np.intp)`, then recompile with `sh FaceBoxes/build_cpu_nms.sh`


**Running PTI:**

The `dataset.json` output from previous step is split into one file per expression. PTI is then started as a batch job twice, once per folder:

```bash
# Edit run_projector_withseg.sh to point at neutral_dir, then:
sbatch /work/courses/digital_human/team4/projects/sbatch/run_projector_withseg.sh

# Edit again for smile_dir, then:
sbatch /work/courses/digital_human/team4/projects/sbatch/run_projector_withseg.sh
```

Output for each: `pti_neutral/.../0/projected_w.npz` and `pti_smile/.../0/projected_w.npz`.

### 3.5.2 Computing and Applying the Direction

```bash
python latent_editing.py --mode edit \
    --a /work/courses/digital_human/team4/projects/outputs/pti_neutral/easy-khair-180-gpc0.8-trans10-025000.pkl/0/projected_w.npz \
    --b /work/courses/digital_human/team4/projects/outputs/pti_smile/easy-khair-180-gpc0.8-trans10-025000.pkl/0/projected_w.npz \
    --target /work/courses/digital_human/team4/projects/outputs/pti_neutral/easy-khair-180-gpc0.8-trans10-025000.pkl/0/projected_w.npz \
    --alphas "-3 -2 -1 0 1 2 3" \
    --layers "4 5 6 7 8" \
    --out /work/courses/digital_human/team4/projects/outputs/task3/expression_edit
```

The `--layers` argument restricts the direction to mid-level layers (4–8), which balances expression change against identity preservation. Using all layers caused too much identity drift.

The output is a strip showing the face transitioning from the opposite of the smile direction to the full smile direction.
