#!/bin/bash

# ==================== 配置 ====================
# 模型路径（SigPhi 训练的模型）
MODEL_PATH="/mnt/nvme1/Processed/output/96G/96Goutput2-phi4/tiny-llava-Phi-4-mini-instruct-siglip2-so400m-patch14-384-base-finetune-down-reason"

# test_rad.json test_slake.json test_pvqa.json
# Med-MoE 数据路径
QUESTION_FILE="/mnt/nvme1/Processed/3vqa/test_pvqa.json"
IMAGE_FOLDER="/mnt/nvme1/Processed/3vqa/images"
OUTPUT_DIR="./eval_results_tinyllava"
 
# 对话模式（Phi-3.5 使用 phi-3）
CONV_MODE="phi-3"

# GPU 配置
CHUNKS=4
GPUS=(0 1 2 3)

# ==================== 检查文件 ====================
if [ ! -f "$QUESTION_FILE" ]; then
    echo "❌ Error: Question file not found: $QUESTION_FILE"
    exit 1
fi

if [ ! -d "$IMAGE_FOLDER" ]; then
    echo "❌ Error: Image folder not found: $IMAGE_FOLDER"
    exit 1
fi

if [ !  -d "$MODEL_PATH" ]; then
    echo "❌ Error: Model not found: $MODEL_PATH"
    exit 1
fi

# 检查本地 tinyllava
if [ ! -d "./tinyllava" ]; then
    echo "❌ Error:  Local tinyllava not found:  ./tinyllava"
    echo "Please copy tinyllava to Med-MoE-main directory"
    exit 1
fi

# ==================== 开始评估 ====================
echo ""
echo "========================================================"
echo "  Evaluating TinyLlava on Med-MoE Dataset"
echo "========================================================"
echo "Model:      $MODEL_PATH"
echo "Dataset:   $QUESTION_FILE"
echo "GPUs:      ${GPUS[@]} (${CHUNKS} chunks)"
echo "Conv:       $CONV_MODE"
echo "Tinyllava: ./tinyllava (local)"
echo "========================================================"
echo ""

mkdir -p $OUTPUT_DIR

# 多 GPU 并行推理
for IDX in $(seq 0 $((CHUNKS-1))); do
    GPU_IDX=${GPUS[$IDX]}
    
    echo "→ Starting GPU $GPU_IDX (Chunk $IDX/$CHUNKS)"
    
    CUDA_VISIBLE_DEVICES=$GPU_IDX python model_vqa_tinyllava_standalone.py \
        --model-path $MODEL_PATH \
        --question-file $QUESTION_FILE \
        --image-folder $IMAGE_FOLDER \
        --answers-file $OUTPUT_DIR/chunk${CHUNKS}_${IDX}.jsonl \
        --temperature 0 \
        --conv-mode $CONV_MODE \
        --num-chunks $CHUNKS \
        --chunk-idx $IDX \
        --max-new-tokens 3048 &
done

wait

echo ""
echo "========================================================"
echo "  Merging results..."
echo "========================================================"

# 合并结果
cat $OUTPUT_DIR/chunk${CHUNKS}_*.jsonl > $OUTPUT_DIR/radvqa.jsonl

echo "✓ Results merged:  $OUTPUT_DIR/radvqa.jsonl"

# 使用 Med-MoE 的评估脚本
echo ""
echo "========================================================"
echo "  Running Med-MoE evaluation..."
echo "========================================================"

python run_eval.py \
    --gt $QUESTION_FILE \
    --pred $OUTPUT_DIR/radvqa.jsonl \
    --output $OUTPUT_DIR/wrong_answers.json

echo ""
echo "========================================================"
echo "  ✓ Evaluation completed!"
echo "========================================================"
echo "Results saved to: $OUTPUT_DIR/"

# pkill -f model_vqa_tinyllava_standalone.py