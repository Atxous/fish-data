#!/bin/bash
#SBATCH --job-name=fish-pipeline-orchestrator
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=36:00:00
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

echo "running fathomnet..."
python3 -m datasets.fathomnet > pipeline_logs/fathomnet_new.log 2>&1 && echo "fathomnet done" || echo "fathomnet failed, see pipeline_logs/fathomnet_new.log"

echo "=== pipeline done: $(date) ==="
