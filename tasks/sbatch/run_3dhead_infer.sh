#!/bin/bash
#SBATCH --job-name=head_stylization_infer
#SBATCH --account=digital_human
#SBATCH --time=00:10:00
#SBATCH --gpus=2080ti:1
#SBATCH --output=/work/courses/digital_human/team4/projects/logs/%j.out
#SBATCH --error=/work/courses/digital_human/team4/projects/logs/%j.err

set -euo pipefail

module purge
module add cuda/11.8

cd /work/courses/digital_human/team4/projects/3d_head_stylization/

source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization

echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

python infer_LD.py \
    --save_path "work_dirs/demo" \
    --G_ckpt_path checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
    --stylized_G_ckpt_path 3d_head_stylization_ckpts/pixar.pth \
    --latent_list_path "example" \
    --synth_sample_num 10