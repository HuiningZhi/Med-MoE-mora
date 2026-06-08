#!/bin/bash

MODEL_PATH="/mnt/nvme1/Processed/output/Final/tiny-llava-Phi-4-mini-instruct-siglip2-so400m-patch14-384-base-finetune-down-share-e6"
DATA_DIR="/mnt/nvme1/Processed/3vqa"

DATASETS=("test_rad" "test_slake" "test_pvqa")

for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "###################################################"
    echo "  Evaluating on ${DATASET}"
    echo "###################################################"
    
    # 更新 evl.sh 中的 QUESTION_FILE
    sed -i "s|QUESTION_FILE=.*|QUESTION_FILE=\"${DATA_DIR}/${DATASET}.json\"|" evl.sh
    
    # 运行评估
    bash evl.sh
    
    echo ""
    echo "✓ ${DATASET} completed!"
    echo ""
done

echo ""
echo "###################################################"
echo "  All evaluations completed!"
echo "###################################################"
echo ""
echo "Results summary:"
ls -lh eval_results_tinyllava/*.jsonl


# pkill -f model_vqa_tinyllava_standalone.py
# transformers              4.49.0