#!/bin/bash
#SBATCH --job-name=MLP_1000runs
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -euo pipefail

module purge
module load python/3.11 cuda/12.4

source "/home/infres/justo-24/ME project/.venv/bin/activate"

cd "/home/infres/justo-24/ME project/pipeline"



# Check dataset exists
if [ ! -f "$DATASET" ]; then
    echo "Error: Dataset not found: $DATASET"
    exit 1
fi



# Job information
echo "Job $SLURM_JOB_ID started on $(hostname) at $(date)"
echo "Dataset: $DATASET"

# Check GPU
nvidia-smi

# Train MLP
python -u train.py \
    --dataset "/home/infres/justo-24/ME project/pipeline/datasets/MLP_1000runs.csv" \
    --model mlp \
    --n-inputs 3 \
    --n-outputs 560 \
    --device cuda \
    --epochs 1500 \
    --batch-size 64 \
    --lr 0.001

echo "Job finished at $(date)"
