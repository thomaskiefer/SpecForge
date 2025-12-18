#!/bin/bash
#SBATCH --job-name=apertus_eagle3
#SBATCH --account=account_name # replace with your own account
#SBATCH --partition=normal
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=12:00:00
#SBATCH --output=apertus_eagle3_%j.out
#SBATCH --error=apertus_eagle3_%j.err
#SBATCH --environment=/users/$USER/.edf/specforge.toml # replace with your own path

# Stop the script if a command fails or if an undefined variable is used
set -eo pipefail

# The sbatch script is executed by only one node.
echo "[sbatch-master] running on $(hostname)"
echo "[sbatch-master] SLURM_NODELIST: $SLURM_NODELIST"
echo "[sbatch-master] SLURM_NNODES: $SLURM_NNODES"
echo "[sbatch-master] SLURM_NODEID: $SLURM_NODEID"

echo "[sbatch-master] define some env vars that will be passed to the compute nodes"

# The defined environment vars will be shared with the other compute nodes.
export MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=12345
export OMP_NUM_THREADS=72

# SpecForge specific paths
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $SCRIPT_DIR)
export TORCHINDUCTOR_CACHE_DIR=$ROOT_DIR/cache/compiled_kernels

# Training configuration
NUM_GPUS_PER_NODE=4
TOTAL_GPUS=$((SLURM_NNODES * NUM_GPUS_PER_NODE))
TP_SIZE=1  # No tensor parallelism needed for 8B model, use data parallelism instead

echo "[sbatch-master] Total GPUs: $TOTAL_GPUS, TP_SIZE: $TP_SIZE"
echo "[sbatch-master] execute command on compute nodes"

# The command that will run on each node
CMD="
# print current environment variables
echo \"[srun] rank=\$SLURM_PROCID host=\$(hostname) noderank=\$SLURM_NODEID localrank=\$SLURM_LOCALID\"

# Set up cache directory
export TORCHINDUCTOR_CACHE_DIR=${ROOT_DIR}/cache/compiled_kernels

# run the training script
torchrun \
    --nnodes=${SLURM_NNODES} \
    --node_rank=\$SLURM_NODEID \
    --nproc_per_node=${NUM_GPUS_PER_NODE} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    ${ROOT_DIR}/scripts/train_eagle3.py \
    --target-model-path swiss-ai/Apertus-8B-Instruct-2509 \
    --draft-model-config ${ROOT_DIR}/configs/apertus-8b-eagle3.json \
    --train-data-path ${ROOT_DIR}/cache/dataset/merged_train_regen.jsonl \
    --output-dir ${ROOT_DIR}/outputs/apertus-8b-eagle3 \
    --num-epochs 10 \
    --batch-size 1 \
    --tp-size ${TP_SIZE} \
    --learning-rate 1e-4 \
    --max-length 4096 \
    --chat-template apertus \
    --cache-dir ${ROOT_DIR}/cache \
    --target-model-backend hf \
    --dist-timeout 60
"

# Submits the CMD to all the processes on all the nodes.
srun --chdir=/tmp bash -c "$CMD"

echo "[sbatch-master] task finished"
