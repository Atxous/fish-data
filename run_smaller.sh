#!/bin/bash
#SBATCH --job-name=fish-pipelines
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=pipeline_master_%A_%a.log
#SBATCH --array=0-3

set -e

# one array task per entry, keep --array in sync with this list
# index:     0         1                  2            3
DATASETS=("coralscapes" "f4k" "marine_detect" "noaa_puget")

CURRENT_DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}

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

echo "=== ${CURRENT_DATASET} start: $(date) ==="

python3 -m datasets.${CURRENT_DATASET} > pipeline_logs/${CURRENT_DATASET}.log 2>&1

if [ $? -eq 0 ]; then
    echo "${CURRENT_DATASET} done"
else
    echo "${CURRENT_DATASET} failed, see pipeline_logs/${CURRENT_DATASET}.log"
fi

echo "=== ${CURRENT_DATASET} concluded: $(date) ==="