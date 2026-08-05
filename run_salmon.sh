#!/bin/bash
#SBATCH --job-name=fish-pipeline-orchestrator
#SBATCH --partition=tig-titanxp
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=pipeline_master_%j.log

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

# repo root on sys.path or 'import datasets' fails in the modules
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

mkdir -p pipeline_logs

echo "=== pipeline start: $(date) ==="

echo "running salmon_computer_vision..."
python3 -m datasets.salmon_computer_vision > pipeline_logs/salmon_computer_vision.log 2>&1 && echo "salmon cv done" || echo "salmon cv failed, see pipeline_logs/salmon_computer_vision.log"

echo "=== pipeline done: $(date) ==="
