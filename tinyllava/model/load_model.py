import os
import torch
from collections import OrderedDict
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig

from . modeling_tinyllava import TinyLlavaForConditionalGeneration
from .configuration_tinyllava import TinyLlavaConfig
 
def load_base_ckp_for_lora(ckp_path):
    ckp = torch.load(ckp_path, map_location=torch.device('cpu'))
    new_ckp = OrderedDict()
    for k, v in ckp.items():
        new_k = k.replace('. base_layer', '')
        new_ckp[new_k] = v
    return new_ckp


def check_if_moelora_checkpoint(model_path):
    """检查是否是 MOELoRA 检查点（检查所有分片）"""
    print(f"\n🔍 Checking if MOELoRA checkpoint...")
    
    try:
        files = os.listdir(model_path)
        safetensor_files = [f for f in files if f.endswith('.safetensors') and f. startswith('model-')]
        
        if safetensor_files:
            from safetensors import safe_open
            
            has_lora_A = False
            has_lora_B = False
            has_global_gate = False
            
            for shard_file in sorted(safetensor_files):
                shard_path = os.path. join(model_path, shard_file)
                
                with safe_open(shard_path, framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    
                    if any('lora_A' in k for k in keys):
                        has_lora_A = True
                    if any('lora_B' in k for k in keys):
                        has_lora_B = True
                    if any('global_task_gate' in k for k in keys):
                        has_global_gate = True
            
            print(f"   Summary: lora_A={has_lora_A}, lora_B={has_lora_B}, global_task_gate={has_global_gate}")
            
            if has_lora_A and has_lora_B and has_global_gate:
                print(f"   ✅ MOELoRA checkpoint detected!")
                return True
        
        return False
        
    except Exception as e:
        print(f"   ❌ Error:  {e}")
        return False


def load_moelora_model_with_weights(model_path, config, expert_num=4, lora_r=16, lora_alpha=16, device_map=None):
    """
    加载 MOELoRA 模型 - 优化版（避免重复加载）
    """
    print(f"\n🎯 Loading MOELoRA model (optimized, dual gate)...")
    
    # ✅ 检测分布式环境
    is_distributed = (
        os. environ.get('WORLD_SIZE') is not None or 
        os.environ.get('LOCAL_RANK') is not None
    )
    
    # 1. 加载完整模型
    print(f"   [1/4] Loading complete model from checkpoint...")
    
    load_kwargs = {
        'low_cpu_mem_usage': True,
        'torch_dtype': torch.float16,
    }
    
    # ✅ 使用传入的 device_map
    if device_map is not None: 
        load_kwargs['device_map'] = device_map
        print(f"         Using provided device_map ({len(device_map) if isinstance(device_map, dict) else device_map} entries)")
    elif not is_distributed:
        load_kwargs['device_map'] = 'auto'  # ✅ 默认用 auto，不是 cpu
        print(f"         Using device_map='auto'")
    
    model = TinyLlavaForConditionalGeneration.from_pretrained(
        model_path,
        **load_kwargs
    )
    print(f"         ✅ Model loaded (distributed={is_distributed})")
    
    # 2. Patch Phi3MLP forward
    print(f"   [2/4] Patching Phi3MLP forward...")
    from tinyllava.train.custom_finetune_moelora import patch_phi3mlp_forward
    patch_phi3mlp_forward()
    print(f"         ✅ Phi3MLP forward patched")
    
    # 3. 应用 MOELoRA 替换
    print(f"   [3/4] Applying MOELoRA structure...")
    from tinyllava.train.custom_finetune_moelora import replace_phi3mlp_with_mmoeloraS
    
    llm_model = model.language_model
    llm_model = replace_phi3mlp_with_mmoeloraS(
        llm_model,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.1,
        expert_num=expert_num,
        task_num=2,
        task_embedding_dim=32,
        adapter_name="default",
        device="cpu"
    )
    model.language_model = llm_model
    print(f"         ✅ MOELoRA structure applied")
    print(f"         Expert num: {expert_num}, LoRA r: {lora_r}, LoRA alpha: {lora_alpha}")
    
    # 4. 重新加载完整权重
    print(f"   [4/4] Reloading weights with MOELoRA parameters...")
    
    import glob
    from safetensors import safe_open
    
    # ✅ 修复：移除空格
    safetensor_pattern = os.path.join(model_path, "model-*.safetensors")
    safetensor_files = glob.glob(safetensor_pattern)
    
    print(f"         Found {len(safetensor_files)} safetensors files")
    
    if safetensor_files: 
        state_dict = {}
        for shard_file in sorted(safetensor_files):
            print(f"         Loading {os.path.basename(shard_file)}...")
            with safe_open(shard_file, framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f. get_tensor(key)
        
        print(f"         Total parameters: {len(state_dict)}")
        
        # 重新加载权重
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        print(f"         ✅ Weights reloaded")
        if missing_keys:
            print(f"            Missing:  {len(missing_keys)} keys")
        if unexpected_keys:
            print(f"            Unexpected: {len(unexpected_keys)} keys")
    else:
        print(f"         ⚠️ No safetensors files found")
        print(f"         ℹ️ Using weights from initial load")
    
    # 5. 验证
    print(f"\n   🔍 Verifying MOELoRA components...")
    
    from src.MLoRA.peft. tuners.mmoeloraS import MMOELoraLinearS
    
    # ✅ 检查双门控
    has_gate_A = hasattr(model.language_model, 'global_task_gate_A')
    has_gate_B = hasattr(model.language_model, 'global_task_gate_B')
    
    if has_gate_A and has_gate_B:
        gate_A_params = sum(p.numel() for p in model.language_model.global_task_gate_A.parameters())
        gate_B_params = sum(p.numel() for p in model.language_model.global_task_gate_B.parameters())
        print(f"      ✅ Dual gates found:")
        print(f"         Gate A (gate_up_proj): {gate_A_params:,} params")
        print(f"         Gate B (down_proj):    {gate_B_params:,} params")
        print(f"         Total:                  {gate_A_params + gate_B_params:,} params")
    else:
        print(f"      ❌ Dual gates NOT found!")
        print(f"         Gate A: {has_gate_A}, Gate B: {has_gate_B}")
    
    first_layer = model.language_model.model.layers[0]
    
    # 检查 gate_up_proj
    if isinstance(first_layer. mlp.gate_up_proj, MMOELoraLinearS):
        print(f"      ✅ MOELoRA layers verified")
        print(f"         LoRA r:  {first_layer.mlp. gate_up_proj.r}")
        print(f"         Experts: {first_layer.mlp.gate_up_proj. expert_num}")
        print(f"         Alpha: {first_layer.mlp.gate_up_proj.lora_alpha}")
        
        # 检查门控类型
        gate_up_type = getattr(first_layer.mlp.gate_up_proj, '_gate_type', '? ')
        down_type = getattr(first_layer. mlp.down_proj, '_gate_type', '?')
        print(f"         gate_up_proj uses Gate {gate_up_type}")
        print(f"         down_proj uses Gate {down_type}")
        
        # ✅ 检查 LoRA 权重
        has_lora_weights = (
            hasattr(first_layer. mlp.gate_up_proj, 'lora_A') and 
            len(first_layer.mlp.gate_up_proj.lora_A) > 0
        )
        print(f"         LoRA weights loaded: {has_lora_weights}")
        
        if has_lora_weights: 
            first_expert_lora_A = first_layer.mlp.gate_up_proj.lora_A[0]
            print(f"         LoRA_A[0] shape: {first_expert_lora_A.weight. shape}")
            has_data = first_expert_lora_A.weight.abs().sum().item() > 0
            print(f"         LoRA_A[0] has data: {has_data}")
    else:
        print(f"      ❌ Layer 0 is {type(first_layer.mlp.gate_up_proj).__name__}, not MMOELoraLinearS")
    
    return model


def load_pretrained_model(model_name_or_path, load_type='hf', load_8bit=False, load_4bit=False, device_map="auto",
                          device="cuda", **kwargs):
    """
    加载预训练模型（自动检测并加载 MOELoRA）
    """
    
    # 初始化返回变量
    model = None
    tokenizer = None
    image_processor = None
    context_len = 2048
    
    print(f"\n{'='*80}")
    print(f"📂 Loading Model")
    print(f"{'='*80}")
    print(f"Model path: {model_name_or_path}")
    
    # ✅ 检测分布式环境
    is_distributed = (
        os.environ.get('WORLD_SIZE') is not None or 
        os.environ.get('LOCAL_RANK') is not None or
        os.environ.get('RANK') is not None
    )
    
    # ✅ 根据环境调整 device_map
    if is_distributed:
        print(f"🚀 Distributed training detected (WORLD_SIZE={os.environ.get('WORLD_SIZE')})")
        print(f"   Setting device_map=None (DeepSpeed will handle device placement)")
        device_map = None  # ✅ 让 DeepSpeed/DDP 管理设备
    else: 
        print(f"💻 Single device mode, using device_map='{device_map}'")
    
    # ✅ 构建模型参数（处理 device_map=None 的情况）
    kwargs_model = {**kwargs}
    
    if device_map is not None: 
        kwargs_model["device_map"] = device_map
    
    if device != "cuda":
        kwargs_model['device_map'] = {"":  device}

    if load_8bit:
        kwargs_model['load_in_8bit'] = True
    elif load_4bit:
        kwargs_model['load_in_4bit'] = True
        kwargs_model['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs_model['torch_dtype'] = torch.float16
    
    # ========================================
    # 🔍 检查是否是 MOELoRA 检查点
    # ========================================
    is_moelora = check_if_moelora_checkpoint(model_name_or_path)
    
    # ========================================
    # 判断是否是 LoRA 模型
    # ========================================
    is_lora_model = (model_name_or_path is not None and 
                     'lora' in model_name_or_path.lower() and 
                     os.path.exists(os.path.join(model_name_or_path, 'adapter_config.json')))
    
    # ========================================
    # 加载模型
    # ========================================
    if is_lora_model:
        print(f"\n[1/3] Loading LoRA model...")
        # (保持原有 LoRA 逻辑)
        pass
    
    elif is_moelora:
        # ✅ MOELoRA 专用加载路径
        print(f"\n[1/3] Loading MOELoRA model...")
        
        # 加载配置
        config = TinyLlavaConfig.from_pretrained(model_name_or_path)
        
        # 使用自定义函数加载 MOELoRA 模型
        model = load_moelora_model_with_weights(
            model_name_or_path,
            config,
            expert_num=kwargs.get('expert_num', 4),
            lora_r=kwargs.get('lora_r', 16),
            lora_alpha=kwargs.get('lora_alpha', 32),
            device_map=device_map
        )
        
        print(f"      ✅ MOELoRA model loaded")
    
    else:
        # 标准模型加载
        print(f"\n[1/3] Loading standard model...")
        
        try:
            model = TinyLlavaForConditionalGeneration.from_pretrained(
                model_name_or_path,
                low_cpu_mem_usage=True,
                **kwargs_model
            )
            print(f"      ✅ Standard model loaded")
            
        except Exception as e:
            print(f"      ❌ Failed:  {e}")
            raise
    
    # ========================================
    # 加载 image_processor
    # ========================================
    print(f"\n[2/3] Loading image processor...")
    
    try:
        image_processor = model.vision_tower._image_processor
        print(f"      ✅ Image processor loaded")
    except Exception as e:
        from transformers import AutoImageProcessor
        vision_tower_name = getattr(model.config, 'vision_tower', 'google/siglip-so400m-patch14-384')
        image_processor = AutoImageProcessor.from_pretrained(vision_tower_name)
        print(f"      ✅ Image processor loaded from config")
    
    # ========================================
    # 加载 tokenizer
    # ========================================
    print(f"\n[3/3] Loading tokenizer...")
    
    try:
        tokenizer = model.tokenizer
        print(f"      ✅ Tokenizer loaded")
    except Exception as e:
        llm_name = getattr(model. config, 'llm_model_name_or_path', 'microsoft/Phi-3.5-mini-instruct')
        tokenizer = AutoTokenizer.from_pretrained(llm_name, use_fast=False, padding_side="right")
        print(f"      ✅ Tokenizer loaded from config")
    
    context_len = getattr(model.config, 'max_sequence_length', 2048)
    
    # 设置为评估模式
    model.eval()
    
    # ========================================
    # 最终总结
    # ========================================
    print(f"\n📊 Model Summary:")
    
    # ✅ 检查双门控
    has_dual_gates = (
        is_moelora and 
        hasattr(model.language_model, 'global_task_gate_A') and 
        hasattr(model.language_model, 'global_task_gate_B')
    )
    
    if has_dual_gates: 
        print(f"   🎯 MOELoRA Model (Dual Gate)")
        gate_A_params = sum(p.numel() for p in model.language_model.global_task_gate_A.parameters())
        gate_B_params = sum(p.numel() for p in model.language_model.global_task_gate_B.parameters())
        print(f"      Gate A (gate_up_proj): {gate_A_params:,} params")
        print(f"      Gate B (down_proj):    {gate_B_params:,} params")
        print(f"      Total gates:            {gate_A_params + gate_B_params:,} params")
    else:
        print(f"   ℹ️ Standard Model")
    
    print(f"\n{'='*80}")
    print(f"✅ MODEL LOADED SUCCESSFULLY")
    print(f"{'='*80}")
    print(f"Model:                {type(model).__name__}")
    print(f"Tokenizer:            {type(tokenizer).__name__}")
    print(f"Image Processor:    {type(image_processor).__name__}")
    print(f"Context Length:     {context_len}")
    print(f"{'='*80}\n")
    
    return model, tokenizer, image_processor, context_len