#!/bin/bash
VT_VERSION=/mnt/nvme1/Processed/HNZ/SigPhi-Med-main/models/openai/clip-vit-large-patch14

JSON_FOLDER="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/llava_med_alignment_2k.json"
IMAGE_FOLDER="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/images"
cd /mnt/nvme1/Processed/Med-MoE-main
export CUDA_VISIBLE_DEVICES=0,1,2,3
deepspeed moellava/train/train_mem.py \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path /mnt/nvme1/Processed/model/phi-2\
    --version plain \
    --data_path ${JSON_FOLDER} \
    --image_folder ${IMAGE_FOLDER} \
    --image_tower $VT_VERSION \
    --image_projector_type mlp2x_gelu \
    --tune_mm_mlp_adapter True \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --bf16 True \
    --output_dir ./checkpoints/llavaphi-2.7b-pretrain \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --evaluation_strategy "no" \
    --save_strategy "steps" \
    --save_steps 24000 \
    --save_total_limit 1 \
    --learning_rate 1e-3 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --dataloader_num_workers 64 \
    --lazy_preprocess True \
    --report_to tensorboard \
    --cache_dir "./cache_dir"



