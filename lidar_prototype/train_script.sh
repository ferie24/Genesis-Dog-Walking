#!/bin/bash
#SBATCH --job-name=genesis_lidar
#SBATCH --partition=gpu
#SBATCH --exclude=rema
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/home/friemen/working_dir/Genesis-Dog-Walking/lidar_prototype/logs/slurm/%j.out

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate test
export PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

cd ~/working_dir/Genesis-Dog-Walking/lidar_prototype

 # --resume-from logs/go2_genesis_rsl_rl_config_B_v036/model_6999.pt\
 # --iterations 3000 \
#python runner.py \
#  --config_name config_B
#  --iterations 10000 \
#  --video-interval 0 \
#  "$@"
python runner.py --config_name config_C --iterations 10000 --video-interval 200 "$@"
#python runner.py --config_name config_D --iterations 10000 --video-interval 0 "$@"
