from modelscope import snapshot_download

# 下载模型
model_id = 'timm/vit_large_patch14_clip_336.openai'

# 设置缓存路径
cache_dir = '/mnt/nvme1/Processed/HNZ/SigPhi-Med-main/models/'

# 使用 modelscope 下载模型
snapshot_download(model_id=model_id, cache_dir=cache_dir)

print(f"Model downloaded to {cache_dir}")
