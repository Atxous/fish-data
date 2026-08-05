#!/bin/bash
#SBATCH --job-name=fish-pipelines
#SBATCH --partition=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --account=vision-beery
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=fishmodel.log

set -e
cd /data/vision/beery/scratch/jahli/datasets/fish-data

# conda's not on PATH in a non-interactive sbatch shell
if [ -f "/usr/local/anaconda3/etc/profile.d/conda.sh" ]; then
    source "/usr/local/anaconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
    source ~/.bashrc
fi

conda activate fish

python -m fishmodel.train --config configs/train_config_yolov.yaml --resume
