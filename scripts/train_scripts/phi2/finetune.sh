#!/bin/bash
VT_VERSION=/mnt/nvme1/Processed/model/clip-vit-large-patch14
JSON_FOLDER="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/llava_med_instruct_2k.json"
IMAGE_FOLDER="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/images"
cd /mnt/nvme1/Processed/Med-MoE-main
export CUDA_VISIBLE_DEVICES=0,1,2,3
deepspeed moellava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path /mnt/nvme1/Processed/model/phi-2\
    --version phi \
    --data_path ${JSON_FOLDER}\
    --image_folder ${IMAGE_FOLDER} \
    --image_tower $VT_VERSION \
    --image_projector_type mlp2x_gelu \
    --pretrain_mm_mlp_adapter ./checkpoints/llavaphi-2.7b-pretrain/mm_projector.bin \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir ./checkpoints/llavaphi-2.7b-finetune-3epoch \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 300 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --cache_dir "./cache_dir"

# ===== 自动导出 router =====
OUTPUT_DIR=./checkpoints/llavaphi-2.7b-finetune-3epoch  # <-- 如果你的 --output_dir 不同，请修改这里
# extract_router.py 放在仓库根目录，使用 python3 调用
python3 ./extract_router.py --ckpt_dir "$OUTPUT_DIR" --out "$OUTPUT_DIR/router.pth" || echo "router extract failed"
# ============================