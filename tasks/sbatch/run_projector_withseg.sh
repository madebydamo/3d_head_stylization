#!/bin/bash
#SBATCH --job-name=head_stylization_projseg
#SBATCH --account=digital_human
#SBATCH --time=00:60:00
#SBATCH --gpus=2080ti:1
#SBATCH --exclude=studgpu-node21
#SBATCH --output=/work/courses/digital_human/team4/projects/logs/%j.out
#SBATCH --error=/work/courses/digital_human/team4/projects/logs/%j.err

set -euo pipefail

module purge
module add cuda/11.8

cd /work/courses/digital_human/team4/projects/PanoHead/

source /work/courses/digital_human/team4/miniforge3/etc/profile.d/conda.sh
conda activate head_stylization


export LD_LIBRARY_PATH=/work/courses/digital_human/team4/miniforge3/envs/head_stylization/lib:$LD_LIBRARY_PATH

echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

python projector_withseg.py \
  --network=/work/courses/digital_human/team4/projects/3d_head_stylization/checkpoints/easy-khair-180-gpc0.8-trans10-025000.pkl \
  --target_img=/work/courses/digital_human/team4/projects/outputs/my_photo \
  --outdir=/work/courses/digital_human/team4/projects/outputs/my_photo_out3 \
  --num-steps=1000 \
  --num-steps-pti=1000
