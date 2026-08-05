#!/bin/bash
#SBATCH --job-name=fish-pipeline-orchestrator
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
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

echo "running mit_river_herring..."
python3 -m datasets.mit_river_herring > pipeline_logs/mit_river_herring.log 2>&1 && echo "mit_river_herring done" || echo "mit_river_herring failed, see pipeline_logs/mit_river_herring.log"

echo "=== pipeline done: $(date) ==="