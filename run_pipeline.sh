#!/bin/bash
#SBATCH --job-name=fish-pipeline
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=pipeline_master_%x_%j.log

# generic one dataset runner
# usage: sbatch --job-name=<dataset> run_pipeline.sh <dataset_module_name>
#   e.g. sbatch --job-name=fathomnet run_pipeline.sh fathomnet

set -e

cd /data/vision/beery/scratch/jahli/datasets/fish-data

# the fish env lives under this miniconda install, conda's not on PATH here
if [ -f "/data/scratch-oc40/jahli/miniconda3/etc/profile.d/conda.sh" ]; then
    source "/data/scratch-oc40/jahli/miniconda3/etc/profile.d/conda.sh"
elif [ -f "/usr/local/anaconda3/etc/profile.d/conda.sh" ]; then
    source "/usr/local/anaconda3/etc/profile.d/conda.sh"
else
    source ~/.bashrc
fi
conda activate fish

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
mkdir -p pipeline_logs

DATASET="$1"
if [ -z "$DATASET" ]; then
    echo "error: no dataset name given. usage: sbatch run_pipeline.sh <dataset>"
    exit 1
fi

echo "=== ${DATASET} start: $(date) ==="
python3 -u -m datasets.${DATASET} > pipeline_logs/${DATASET}.log 2>&1 \
    && echo "${DATASET} done" \
    || { echo "${DATASET} failed, see pipeline_logs/${DATASET}.log"; exit 1; }
echo "=== ${DATASET} concluded: $(date) ==="
