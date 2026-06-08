"""
扩展的 Trainer，支持 MOELoRA 的 task_id 传递和 safetensors 分片保存
"""
import os
import torch
from . tinyllava_trainer import LLaVATrainer
import sys

class MOELoRATrainer(LLaVATrainer):
    """
    扩展的 Trainer，支持：
    1. 在每次前向传播前将 task_ids 设置到 MLP 层
    2. 使用 safetensors 格式分片保存（model-*. safetensors）
    """
    
    def __init__(self, *args, **kwargs):
        # 在调用父类前保存引用
        train_dataset_ref = kwargs.get('train_dataset', None)
        
        super().__init__(*args, **kwargs)
        
        print("✅ Using MOELoRATrainer with task_id support and safetensors saving")
        self._last_logged_step = -1  # ✅ 改：追踪上次打印的 step
        self._log_interval = 100      # ✅ 新增：每 100 步打印一次
        
        # 保存 train_dataset
        if train_dataset_ref is not None:
            self.train_dataset = train_dataset_ref
        elif hasattr(self, 'train_dataset'):
            pass  # 父类已设置
        else:
            self.train_dataset = None
        
        # ✅ 验证
        if self.train_dataset is not None:
            print(f"   ✅ Train dataset: {len(self.train_dataset)} samples")
            print(f"   ✅ Dataset type: {type(self.train_dataset)}")
            print(f"   ✅ Expert weights logging: Every {self._log_interval} steps")
            # 测试访问第一个样本
            try:
                test_sample = self.train_dataset. list_data_dict[0]
                print(f"   ✅ Test access: {list(test_sample.keys())}")
            except Exception as e: 
                print(f"   ⚠️ Cannot access list_data_dict: {e}")
        else:
            print(f"   ❌ Train dataset is None!")
    
    def _save(self, output_dir=None, state_dict=None):
        """
        重写保存方法 - 强制使用 safetensors 格式
        """
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"💾 Saving model to {output_dir}")
        print(f"   Format: safetensors (sharded)")
        
        try:
            # 尝试直接保存
            self.model.save_pretrained(
                output_dir,
                state_dict=state_dict,
                safe_serialization=True,
                max_shard_size="5GB"
            )
            print(f"✅ Saved with safetensors format")
        
        except RuntimeError as e:
            if "shared tensors" in str(e).lower():
                print(f"⚠️ Shared tensor detected, cleaning state_dict...")
                # 清理共享张量后重试
                self._save_with_cleaned_state_dict(output_dir, state_dict)
            else:
                raise
        
        # 保存 tokenizer 和训练参数
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
        print(f"✅ Checkpoint saved to {output_dir}")
    
    def _save_with_cleaned_state_dict(self, output_dir, state_dict=None):
        """
        清理共享门控后保存 - 使用 safetensors 格式
        
        策略：
        1. 移除所有层内的 _global_gate 引用
        2. 克隆共享权重（embed_tokens 和 lm_head）
        """
        print("   Cleaning shared gate references and shared weights...")
        
        # 获取 state_dict
        if state_dict is None: 
            state_dict = self. model.state_dict()
        
        # 创建清理后的 state_dict
        cleaned_state_dict = {}
        removed_count = 0
        kept_count = 0
        
        for key, value in state_dict.items():
            # ✅ 跳过层内的 _global_gate 引用
            if '._global_gate.' in key:
                removed_count += 1
                continue
            
            # ✅ 克隆共享的 embed_tokens 和 lm_head
            if key in ['language_model.lm_head.weight', 'language_model.model.embed_tokens.weight']: 
                # 克隆张量以打破共享
                cleaned_state_dict[key] = value. clone()
                kept_count += 1
            else:
                cleaned_state_dict[key] = value
                kept_count += 1
        
        print(f"   Original keys: {len(state_dict)}")
        print(f"   Removed keys:    {removed_count} (layer _global_gate references)")
        print(f"   Kept keys:     {kept_count}")
        
        # 验证主门控是否保留
        main_gate_keys = [k for k in cleaned_state_dict. keys() 
                        if 'global_task_gate' in k and '._global_gate' not in k]
        if main_gate_keys:
            print(f"   ✅ Main gate preserved: {len(main_gate_keys)} keys")
            for key in main_gate_keys: 
                print(f"      - {key}")
        else:
            print(f"   ⚠️ Warning: No main gate keys found!")
        
        # ✅ 验证没有 _global_gate 残留
        remaining_global_gate = [k for k in cleaned_state_dict.keys() if '._global_gate.' in k]
        if remaining_global_gate:
            print(f"   ⚠️ Warning: Still have {len(remaining_global_gate)} _global_gate keys:")
            for k in remaining_global_gate[: 5]: 
                print(f"      - {k}")
            raise ValueError(f"Failed to clean all _global_gate references!")
        
        # 使用清理后的 state_dict 保存
        try:
            self.model.save_pretrained(
                output_dir,
                state_dict=cleaned_state_dict,
                safe_serialization=True,      # ✅ 使用 safetensors
                max_shard_size="5GB"
            )
            
            print(f"   ✅ Saved with safetensors (cleaned)")
            
            # 验证保存的文件
            saved_files = os.listdir(output_dir)
            safetensors_files = [f for f in saved_files if f.endswith('.safetensors') and f.startswith('model-')]
            
            if safetensors_files:
                print(f"   ✅ Verified safetensors files:")
                for f in sorted(safetensors_files):
                    size_mb = os.path.getsize(os.path.join(output_dir, f)) / (1024*1024)
                    print(f"      - {f} ({size_mb:.1f} MB)")
        
        except Exception as e:
            print(f"   ❌ Failed even after cleaning: {e}")
            # 如果还是失败，尝试 safe_serialization=False
            print(f"   🔄 Trying with safe_serialization=False...")
            try:
                self. model.save_pretrained(
                    output_dir,
                    state_dict=cleaned_state_dict,
                    safe_serialization=False,  # 使用 PyTorch 格式
                    max_shard_size="5GB"
                )
                print(f"   ✅ Saved with PyTorch format (cleaned)")
            except Exception as e2:
                print(f"   ❌ Still failed: {e2}")
                raise
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        重写 compute_loss，在前向传播前设置 task_ids
        """
        # ✅ 1. 首先移除所有自定义字段
        task_ids = inputs.pop('task_ids', None)
        sample_indices = inputs.pop('sample_indices', None)  # ✅ 必须 pop，否则会传给模型
        
        if task_ids is None:  
            print("❌ ERROR: No task_ids in batch!")
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        
        # ✅ 2. 初始化计数器
        if not hasattr(self, '_sample_log_count'):
            self._sample_log_count = 0
        
        
        # ✅ 4. 设置 task_ids 到设备
        device = next(model.parameters()).device
        if not isinstance(task_ids, torch. Tensor):
            task_ids = torch.tensor(task_ids, dtype=torch. long)
        task_ids = task_ids.to(device)
        
        # ✅ 5. 设置到 MLP 层
        if hasattr(model, 'module'):
            actual_model = model.module
        else:
            actual_model = model
        
        llm = None
        if hasattr(actual_model, 'language_model'):
            llm = actual_model.language_model
        elif hasattr(actual_model, 'llm'):
            llm = actual_model.llm
        elif hasattr(actual_model, 'model') and hasattr(actual_model.model, 'layers'):
            llm = actual_model
        
        if llm and hasattr(llm, 'model') and hasattr(llm.model, 'layers'):
            for layer in llm.model.layers:
                if hasattr(layer, 'mlp'):
                    layer.mlp._task_id = task_ids
        
        # ✅ 6. 调用父类
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    # ✅ 新增：每个 epoch 结束时打印专家权重
    def log_expert_weights(self, current_step):
        """
        打印当前的专家权重分布（每 100 步一次）
        """
        # ✅ 改：检查是否到达打印间隔
        if current_step % self._log_interval != 0:
            return
        
        # ✅ 改：��免重复打印同一个 step
        if current_step == self._last_logged_step:
            return
        
        self._last_logged_step = current_step  # ✅ 改：更新为当前 step
        
        # ✅ 改：计算当前 epoch（仅用于显示）
        steps_per_epoch = len(self.get_train_dataloader())
        current_epoch = current_step / steps_per_epoch
        
        # 获取模型（处理包装）
        if hasattr(self.model, 'module'):
            actual_model = self.model.module
        else:
            actual_model = self.model
        
        # 定位到 LLM
        llm = None
        if hasattr(actual_model, 'language_model'):
            llm = actual_model.language_model
        elif hasattr(actual_model, 'llm'):
            llm = actual_model.llm
        
        # 检查是否有双门控
        if llm is None or not hasattr(llm, 'global_task_gate_A') or not hasattr(llm, 'global_task_gate_B'):
            return
        
        # ✅ 新增：强制刷新输出

        sys.stdout.flush()
        
        # ✅ 改：打印标题，显示 Step 和 Epoch
        print("\n" + "="*80)
        print(f"📊 EXPERT WEIGHTS - Step {current_step} (Epoch {current_epoch:.2f})")
        print("="*80)
        
        task_mapping = {
            'OPEN': 0,
            'CLOSED': 1
        }
        
        gate_A_device = next(llm. global_task_gate_A. parameters()).device
        gate_B_device = next(llm. global_task_gate_B. parameters()).device
        
        with torch.no_grad():
            for task_name, task_id in task_mapping.items():
                # 创建 task tensor
                task_tensor_A = torch.tensor([task_id], dtype=torch.long, device=gate_A_device)
                task_tensor_B = torch. tensor([task_id], dtype=torch.long, device=gate_B_device)
                
                # 获取专家权重
                expert_weights_A = llm.global_task_gate_A(task_tensor_A)
                expert_weights_B = llm.global_task_gate_B(task_tensor_B)
                
                print(f"\n🎯 {task_name} (Task ID={task_id}):")
                
                # Gate A 可视化
                print(f"   Gate A (gate_up_proj):")
                weights_A = expert_weights_A[0]. cpu().numpy()
                print(f"     Expert weights: {weights_A}")
                max_expert_A = expert_weights_A[0].argmax().item()
                for i, weight in enumerate(weights_A):
                    bar = "█" * int(weight * 40)
                    marker = " ⭐" if i == max_expert_A else ""
                    print(f"       Expert {i}:  {weight:.4f} |{bar: <40}|{marker}")
                
                # Gate B 可视化
                print(f"   Gate B (down_proj):")
                weights_B = expert_weights_B[0].cpu().numpy()
                print(f"     Expert weights:  {weights_B}")
                max_expert_B = expert_weights_B[0].argmax().item()
                for i, weight in enumerate(weights_B):
                    bar = "█" * int(weight * 40)
                    marker = " ⭐" if i == max_expert_B else ""
                    print(f"       Expert {i}: {weight:.4f} |{bar:<40}|{marker}")
                
                # 计算熵（衡量专家分布的均匀性）
                entropy_A = -torch.sum(expert_weights_A[0] * torch.log(expert_weights_A[0] + 1e-10)).item()
                entropy_B = -torch.sum(expert_weights_B[0] * torch.log(expert_weights_B[0] + 1e-10)).item()
                max_entropy = -torch. log(torch.tensor(1.0 / expert_weights_A.shape[1])).item()
                
                print(f"   Entropy:  Gate A={entropy_A:.4f}, Gate B={entropy_B:.4f} (max={max_entropy:.4f})")
                print(f"   Specialization: Gate A={1 - entropy_A/max_entropy:.2%}, Gate B={1 - entropy_B/max_entropy:.2%}")
        
        print("="*80 + "\n")
    
    # ✅ 新增：再次强制刷新输出
    sys.stdout.flush()
    
    def training_step(self, model, inputs, num_items_in_batch=None):
        """
        重写 training_step，在每个 step 后检查是否需要打印专家权重
        """
        loss = super().training_step(model, inputs, num_items_in_batch)
        
        # ✅ 检查是否需要打印专家权重（每个 epoch 一次）
        if self. state.global_step > 0:
            self.log_expert_weights(self.state.global_step)
        
        return loss