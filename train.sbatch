#!/bin/bash
#SBATCH --job-name=train_oil_painting
#SBATCH --account=digital_human_jobs
#SBATCH --partition=jobs
#SBATCH --gpus=2080ti:1
#SBATCH --time=3-00:00:00
#SBATCH --output=/work/courses/digital_human/team4/projects/3d_head_stylization/train.out
set -e

echo "=========================================="
echo "Job started at: $(date)"
echo "Node: $(hostname)"
echo "GPU allocated: 2080 Ti"
echo "=========================================="

. /etc/profile.d/modules.sh
module add cuda/11.8
source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization_1
cd /work/courses/digital_human/team4/projects/3d_head_stylization

# ============================================================
# CONFIG - change only this line if you want a new experiment
# ============================================================
SAVE_DIR="work_dirs/train_comic"

# ============================================================
# Environment setup (required for stable 2080 Ti runs)
# ============================================================
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_HOME=$CONDA_PREFIX
export CUDA_PATH=$CONDA_PREFIX
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"

# Clean + fast plugin cache (prevents future hangs on other nodes)
export TORCH_EXTENSIONS_DIR=/tmp/${USER}_eg3d_ext
rm -rf $TORCH_EXTENSIONS_DIR
mkdir -p $TORCH_EXTENSIONS_DIR

# ============================================================
# Prepare output directory
# ============================================================
mkdir -p "$SAVE_DIR"

# Show GPU status
nvidia-smi
echo "=========================================="
echo "Starting training → saving to: $SAVE_DIR"
echo "=========================================="

python train_LD_lowgpu.py \
  --prompt "Portrait in comic style" \
  --save_path "$SAVE_DIR" \
  --diff_ckpt_path models/Realistic_Vision_V5.1_noVAE \
  --G_ckpt_path checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
  --use_lowrank 0 \
  --lpips_base_weight 0.05 \
  --total_it 10000 \
  --freq_log_imgs 100 \
  --freq_log_ckpt 500

echo "=========================================="
echo "Training finished at: $(date)"
echo "=========================================="
