#!/bin/bash
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $SCRIPT_DIR)
export TORCHINDUCTOR_CACHE_DIR=$ROOT_DIR/cache/compiled_kernels

# train eagle3 for Apertus-8B-Instruct-2509
NUM_GPUS=${1:-1}
TP_SIZE=${2:-1}

torchrun \
    --standalone \
    --nproc_per_node $NUM_GPUS \
    $ROOT_DIR/scripts/train_eagle3.py \
    --target-model-path swiss-ai/Apertus-8B-Instruct-2509 \
    --draft-model-config ${ROOT_DIR}/configs/apertus-8b-eagle3.json \
    --train-data-path $ROOT_DIR/cache/dataset/merged_train_regen.jsonl \
    --output-dir $ROOT_DIR/outputs/apertus-8b-eagle3 \
    --num-epochs 10 \
    --batch-size 1 \
    --tp-size $TP_SIZE \
    --learning-rate 1e-4 \
    --max-length 4096 \
    --chat-template apertus \
    --cache-dir $ROOT_DIR/cache \
    --target-model-backend hf \
    --dist-timeout 60
