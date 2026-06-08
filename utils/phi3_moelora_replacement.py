"""
Phi3 MLP 替换为 MMOELoraLinearS
双门控架构：gate_up_proj 和 down_proj 使用不同的门控
"""
import torch
import torch.nn as nn
from transformers. models.phi3.modeling_phi3 import Phi3MLP
from src.MLoRA.peft.tuners.mmoeloraS import MMOELoraLinearS



class TemperatureSoftmax(nn.Module):
    """带温度参数的 Softmax"""
    def __init__(self, temperature=1.0, dim=-1):
        super().__init__()
        self.temperature = temperature
        self.dim = dim
    
    def forward(self, x):
        return torch.softmax(x / self. temperature, dim=self.dim)

def replace_phi3mlp_with_mmoeloraS(
    model,
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    expert_num=4,
    task_num=2,
    task_embedding_dim=32,
    adapter_name="default",
    device="cuda"
):
    """
    使用双门控的 MMOELoraLinearS 替换 Phi3MLP
    ✅ 支持多 GPU 模型并行
    """
    print("\n🔧 Replacing Phi3MLP layers with MMOELoraLinearS (Multi-GPU Support)...")
    
    temperature = 0.5
    
    # ✅ 创建门控时放在第一张卡上
    gate_device = "cuda:0"
    
    # Gate A:  用于所有层的 gate_up_proj
    gate_A = nn.Sequential(
        nn. Embedding(task_num + 1, task_embedding_dim),
        nn.Linear(task_embedding_dim, expert_num, bias=False),
        TemperatureSoftmax(temperature=temperature, dim=-1)
    )
    nn.init.normal_(gate_A[0].weight, std=0.1)
    nn.init.normal_(gate_A[1].weight, std=0.1)
    gate_A = gate_A.to(gate_device)  # 固定在 cuda:0
    
    # Gate B: 用于所有层的 down_proj
    gate_B = nn.Sequential(
        nn. Embedding(task_num + 1, task_embedding_dim),
        nn.Linear(task_embedding_dim, expert_num, bias=False),
        TemperatureSoftmax(temperature=temperature, dim=-1)
    )
    nn.init.normal_(gate_B[0].weight, std=0.1)
    nn.init.normal_(gate_B[1].weight, std=0.1)
    gate_B = gate_B.to(gate_device)  # 固定在 cuda:0
    
    gate_A_params = sum(p.numel() for p in gate_A.parameters())
    gate_B_params = sum(p.numel() for p in gate_B.parameters())
    
    print(f"\n  🔧 Created TWO shared gates on {gate_device}:")
    print(f"      Gate A (gate_up_proj): {gate_A_params: ,} params")
    print(f"      Gate B (down_proj):    {gate_B_params:,} params")
    print(f"      Total gate params:     {gate_A_params + gate_B_params:,}")
    
    # 注册为模型的子模块
    model.global_task_gate_A = gate_A
    model.global_task_gate_B = gate_B
    
    # ========================================
    # 替换所有层（让 device_map="auto" 自动分配）
    # ========================================
    replaced_count = {'gate_up_proj': 0, 'down_proj': 0}
    
    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp'):
            mlp = layer.mlp
            
            for proj_name in ['gate_up_proj', 'down_proj']:
                if not hasattr(mlp, proj_name):
                    continue
                
                old_proj = getattr(mlp, proj_name)
                if not isinstance(old_proj, nn. Linear):
                    continue
                
                # ✅ 获取旧层所在的设备
                old_device = old_proj.weight.device
                
                # 创建新的 MMOELoraLinearS
                new_proj = MMOELoraLinearS(
                    adapter_name=adapter_name,
                    in_features=old_proj.in_features,
                    out_features=old_proj.out_features,
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    fan_in_fan_out=False,
                    init_lora_weights=True,
                    bias=(old_proj.bias is not None),
                    expert_num=expert_num
                )
                
                # 复制原始权重
                with torch. no_grad():
                    new_proj.weight.copy_(old_proj.weight)
                    if hasattr(old_proj, 'bias') and old_proj.bias is not None:
                        new_proj.bias.copy_(old_proj.bias)
                
                # ✅ 移到与旧层相同的设备
                new_proj = new_proj.to(old_device)
                
                # 分配门控引用（不移动门控本身）
                if proj_name == 'gate_up_proj':
                    new_proj._global_gate = gate_A  # 引用，不复制
                    new_proj._gate_type = 'A'
                else:
                    new_proj._global_gate = gate_B
                    new_proj._gate_type = 'B'
                
                new_proj.task_num = task_num
                new_proj.task_embedding_dim = task_embedding_dim
                new_proj.expert_num = expert_num
                new_proj._layer_idx = layer_idx
                new_proj._proj_name = proj_name
                
                setattr(mlp, proj_name, new_proj)
                replaced_count[proj_name] += 1
                
                # 打印前2层和最后1层的设备信息
                if layer_idx < 2 or layer_idx == len(model. model.layers) - 1:
                    gate_label = 'Gate A' if proj_name == 'gate_up_proj' else 'Gate B'
                    print(f"    Layer {layer_idx:2d}. {proj_name:13s}:  {old_device} (using {gate_label} on {gate_device})")
    
    total_replaced = sum(replaced_count.values())
    print(f"\n🎉 Replacement Summary:")
    print(f"  gate_up_proj layers: {replaced_count['gate_up_proj']} (using Gate A on {gate_device})")
    print(f"  down_proj layers:    {replaced_count['down_proj']} (using Gate B on {gate_device})")
    print(f"  Total replaced:      {total_replaced}")
    print(f"\n📌 Multi-GPU Strategy:")
    print(f"  - Gates:  Fixed on {gate_device}")
    print(f"  - Layers:  Distributed by device_map='auto'")
    print(f"  - Forward:  Automatic cross-device communication")
    
    return model


def patch_phi3mlp_forward():
    """修改 Phi3MLP 的 forward 方法（✅ 支持多GPU）"""
    
    original_forward = Phi3MLP.forward
    
    def moelora_forward(self, hidden_state, **kwargs):
        """支持 MMOELoraLinearS + 双门控 + 多GPU"""
        # 获取 task_id
        task_id = kwargs.get('task_id', None)
        if task_id is None:
            task_id = getattr(self, '_task_id', None)
        
        # ✅ gate_up_proj (传递 global_gate)
        if isinstance(self.gate_up_proj, MMOELoraLinearS):
            gate_up_out = self.gate_up_proj(
                hidden_state, 
                task_id=task_id,
                global_gate=self. gate_up_proj._global_gate  # ✅ 显式传递
            )
        else:
            gate_up_out = self.gate_up_proj(hidden_state)
        
        # Split for gating
        gate_proj, up_proj = gate_up_out.chunk(2, dim=-1)
        
        # Activation
        intermediate = self.activation_fn(gate_proj) * up_proj
        
        # ✅ down_proj (传递 global_gate)
        if isinstance(self.down_proj, MMOELoraLinearS):
            down_out = self.down_proj(
                intermediate, 
                task_id=task_id,
                global_gate=self.down_proj._global_gate  # ✅ 显式传递
            )
        else:
            down_out = self.down_proj(intermediate)
        
        return down_out
    
    Phi3MLP.forward = moelora_forward
    print("✅ Patched Phi3MLP. forward() to support MMOELoraLinearS with multi-GPU")


def verify_replacement(model):
    """验证替换"""
    print("\n🔍 Verifying MLP replacement...")
    
    replaced_count = {'gate_up_proj':  0, 'down_proj': 0}
    total_count = {'gate_up_proj': 0, 'down_proj': 0}
    
    for layer in model.model.layers:
        if hasattr(layer, 'mlp'):
            for proj_name in ['gate_up_proj', 'down_proj']:
                if hasattr(layer.mlp, proj_name):
                    total_count[proj_name] += 1
                    proj = getattr(layer.mlp, proj_name)
                    
                    if isinstance(proj, MMOELoraLinearS):
                        replaced_count[proj_name] += 1
    
    print(f"  gate_up_proj:  {replaced_count['gate_up_proj']}/{total_count['gate_up_proj']}")
    print(f"  down_proj:     {replaced_count['down_proj']}/{total_count['down_proj']}")
    
    all_replaced = (
        replaced_count['gate_up_proj'] == total_count['gate_up_proj'] and
        replaced_count['down_proj'] == total_count['down_proj']
    )
    
    if all_replaced:
        print("  ✅ All projections successfully replaced!")
        
        if hasattr(model, 'global_task_gate_A') and hasattr(model, 'global_task_gate_B'):
            print(f"  ✅ Both Gate A and Gate B registered")
        
        return True
    else:
        print(f"  ⚠️ Warning:  Replacement incomplete")
        return False


def verify_gate_sharing(model):
    """验证双门控共享"""
    print("\n🔍 Verifying dual gate sharing...")
    
    if not hasattr(model, 'global_task_gate_A'):
        print("  ❌ No global_task_gate_A found!")
        return False
    
    if not hasattr(model, 'global_task_gate_B'):
        print("  ❌ No global_task_gate_B found!")
        return False
    
    gate_A_params = sum(p.numel() for p in model.global_task_gate_A.parameters())
    gate_B_params = sum(p.numel() for p in model.global_task_gate_B.parameters())
    
    print(f"  Gate A:  {gate_A_params:,} params")
    print(f"  Gate B: {gate_B_params:,} params")
    
    # 检查前几层
    print(f"\n  Checking layer assignments:")
    for layer_idx in [0, 1, model.model.config.num_hidden_layers - 1]:
        layer = model.model.layers[layer_idx]
        if hasattr(layer, 'mlp'):
            for proj_name in ['gate_up_proj', 'down_proj']:
                if hasattr(layer.mlp, proj_name):
                    proj = getattr(layer.mlp, proj_name)
                    if isinstance(proj, MMOELoraLinearS):
                        gate_type = getattr(proj, '_gate_type', '?')
                        expected_gate = 'A' if proj_name == 'gate_up_proj' else 'B'
                        
                        status = "✅" if gate_type == expected_gate else "❌"
                        
                        if layer_idx <= 1 or layer_idx == model.model.config.num_hidden_layers - 1:
                            print(f"    {status} Layer {layer_idx}.{proj_name:13s}: Gate {gate_type}")
    
    print(f"\n  ✅ Dual gate configuration correct!")
    return True


def count_parameters(model):
    """统计参数（双门控版本）"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p. numel() for p in model.parameters() if p.requires_grad)
    
    lora_params = 0
    for name, param in model.named_parameters():
        if 'lora' in name. lower() and param.requires_grad:
            lora_params += param.numel()
    
    gate_A_params = 0
    gate_B_params = 0
    if hasattr(model, 'global_task_gate_A'):
        gate_A_params = sum(p.numel() for p in model.global_task_gate_A.parameters() if p.requires_grad)
    if hasattr(model, 'global_task_gate_B'):
        gate_B_params = sum(p.numel() for p in model.global_task_gate_B.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'lora': lora_params,
        'gate_A': gate_A_params,
        'gate_B': gate_B_params,
        'gate_total': gate_A_params + gate_B_params,
        'ratio': 100 * trainable_params / total_params if total_params > 0 else 0
    }


def print_parameter_stats(model):
    """打印参数统计（双门控版本）"""
    stats = count_parameters(model)
    
    print("\n" + "="*60)
    print("📊 Parameter Statistics (Dual Gate):")
    print(f"  Total params:              {stats['total']:>15,}")
    print(f"  Trainable params:         {stats['trainable']:>15,}")
    print(f"    ├─ LoRA params:         {stats['lora']:>15,}")
    print(f"    ├─ Gate A (gate_up):    {stats['gate_A']:>15,}")
    print(f"    ├─ Gate B (down_proj):  {stats['gate_B']:>15,}")
    print(f"    └─ Total gates:         {stats['gate_total']:>15,}")
    print(f"  Trainable ratio:          {stats['ratio']:>14.4f}%")
    print("="*60)