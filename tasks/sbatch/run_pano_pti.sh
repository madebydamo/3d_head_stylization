#!/bin/bash
#SBATCH --job-name=head_stylization_infer
#SBATCH --account=digital_human
#SBATCH --time=00:60:00
#SBATCH --gpus=2080ti:1
#SBATCH --output=/work/courses/digital_human/team4/projects/logs/%j.out
#SBATCH --error=/work/courses/digital_human/team4/projects/logs/%j.err

set -euo pipefail

module purge
module add cuda/11.8

cd /work/courses/digital_human/team4/projects/PanoHead/

source /work/courses/digital_human/team4/miniforge3/bin/activate
conda activate head_stylization

echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

python projector.py --outdir=out --target=~/mytargetimg.png \\
        --network=https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl