# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
# Make it more memory efficient by monkey patching the LLaMA model with FlashAttn.

import argparse
from moellava.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn

# 应用 FlashAttention 优化
replace_llama_attn_with_flash_attn()

# 导入训练函数
from moellava.train.train import train

# 解析命令行参数
def parse_args():
    parser = argparse.ArgumentParser()

    # 超参数
    parser.add_argument("--model_name_or_path", type=str, default="/mnt/nvme1/Processed/model/phi-2", help="模型路径")
    parser.add_argument("--version", type=str, default="plain", help="版本类型")
    parser.add_argument("--data_path", type=str, default="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/llava_med_alignment_2k.json", help="训练数据路径")
    parser.add_argument("--image_folder", type=str, default="/mnt/nvme1/Processed/lavamed-dataset/LLaVA-Med-dataset/images", help="图像文件夹路径")
    parser.add_argument("--image_tower", type=str, default="/mnt/nvme1/Processed/HNZ/SigPhi-Med-main/models/openai/clip-vit-large-patch14", help="图像塔路径")
    parser.add_argument("--image_projector_type", type=str, default="mlp2x_gelu", help="图像投影类型")
    parser.add_argument("--tune_mm_mlp_adapter", type=bool, default=True, help="是否微调 MLP 适配器")
    parser.add_argument("--mm_vision_select_layer", type=int, default=-2, help="选择视觉层")
    parser.add_argument("--mm_use_im_start_end", type=bool, default=False, help="是否使用图像开始/结束标记")
    parser.add_argument("--mm_use_im_patch_token", type=bool, default=False, help="是否使用图像补丁标记")
    parser.add_argument("--bf16", type=bool, default=True, help="是否使用 BF16")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/llavaphi-2.7b-pretrain")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4, help="每设备训练批次大小")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4, help="每设备评估批次大小")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步骤")
    parser.add_argument("--evaluation_strategy", type=str, default="no", help="评估策略")
    parser.add_argument("--save_strategy", type=str, default="steps", help="保存策略")
    parser.add_argument("--save_steps", type=int, default=24000, help="保存步骤")
    parser.add_argument("--save_total_limit", type=int, default=1, help="最大保存数量")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减")
    parser.add_argument("--warmup_ratio", type=float, default=0.03, help="学习率预热比例")
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine", help="学习率调度类型")
    parser.add_argument("--logging_steps", type=int, default=1, help="日志记录步数")
    parser.add_argument("--tf32", type=bool, default=True, help="是否使用 TF32")
    parser.add_argument("--model_max_length", type=int, default=2048, help="模型最大长度")
    parser.add_argument("--gradient_checkpointing", type=bool, default=True, help="是否启用梯度检查点")
    parser.add_argument("--dataloader_num_workers", type=int, default=64, help="数据加载器的工作进程数")
    parser.add_argument("--lazy_preprocess", type=bool, default=True, help="是否懒加载数据")
    parser.add_argument("--report_to", type=str, default="tensorboard", help="报告方式")
    parser.add_argument("--cache_dir", type=str, default="./cache_dir", help="缓存目录")

    return parser.parse_args()

# 主函数
if __name__ == "__main__":
    # 获取命令行参数
    args = parse_args()

    # 传递参数给训练函数
    print("Starting training with the following parameters:")
    print(f"Model path: {args.model_name_or_path}")
    print(f"Data path: {args.data_path}")
    print(f"Image folder: {args.image_folder}")
    print(f"Output directory: {args.output_dir}")

    # 调用训练函数
    train(args)
