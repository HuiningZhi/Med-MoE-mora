# extract_router.py
from transformers import AutoModelForCausalLM
import torch
import transformers
model_dir = "/mnt/nvme1/Processed/Med-MoE-main/checkpoints/llavaphi-2.7b-finetune-3epoch"  # 替换为你的 checkpoint 目录
out_router = "router.pth"

# 使用 trust_remote_code=True 因为仓库有自定义 model 类
model = transformers.LlamaForCausalLM.from_pretrained(model_dir, trust_remote_code=True, device_map="cpu")
# 查找路由层名字（可能因实现略有不同）
for n, p in model.named_parameters():
    if 'wg' in n or 'fc1' in n:
        print(n)

# 假设路由层参数名中包含 fc1.weight / fc1.bias 或 wg.weight/wg.bias 等
# 根据打印的名字决定如何取出。下面给一个常见的示例：寻找 fc1.weight / fc1.bias
state = {}
for n, p in model.named_parameters():
    if n.endswith('fc1.weight'):
        state['fc1.weight'] = p.detach().cpu()
    if n.endswith('fc1.bias'):
        state['fc1.bias'] = p.detach().cpu()

if 'fc1.weight' not in state:
    raise RuntimeError("没找到 fc1.weight，请根据上面打印的名字修改脚本以匹配路由参数名")

torch.save(state, out_router)
print(f"Saved router to {out_router}")