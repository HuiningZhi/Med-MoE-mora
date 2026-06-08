"""
Standalone TinyLlava evaluation script for Med-MoE
支持三种门控架构：无门控、全局门控、双门控
"""
import argparse
import torch
import os
import json
from tqdm import tqdm
import math
from PIL import Image
import sys
import numpy as np

# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass

# ==================== 使用本地 tinyllava ====================
LOCAL_TINYLLAVA = os.path.join(os.path.dirname(__file__), 'tinyllava')
if os.path.exists(LOCAL_TINYLLAVA):
    sys.path.insert(0, os.path.dirname(__file__))
    print(f"✓ Using local tinyllava:    {LOCAL_TINYLLAVA}")
else:
    print(f"❌ Local tinyllava not found:    {LOCAL_TINYLLAVA}")
    sys.exit(1)

# ==================== Phi-3.5 紧急补丁 ====================
def apply_phi3_emergency_patch():
    """在导入 tinyllava 前就修复 Phi-3.5 配置"""
    try:
        from transformers. models.phi3.configuration_phi3 import Phi3Config
        
        if not hasattr(Phi3Config, '__emergency_patched__'):
            print("🔧 Applying emergency Phi-3.5 compatibility patch...")
            
            original_init = Phi3Config.__init__
            
            def patched_init(self, *args, **kwargs):
                kwargs. setdefault('sliding_window', None)
                kwargs.setdefault('qk_layernorm', False)
                kwargs.setdefault('attention_dropout', 0.0)
                
                original_init(self, *args, **kwargs)
                
                for attr, default in [
                    ('partial_rotary_factor', 0.5),
                    ('sliding_window', None),
                    ('qk_layernorm', False),
                    ('attention_dropout', 0.0),
                ]:
                    if not hasattr(self, attr):
                        object.__setattr__(self, attr, default)
            
            Phi3Config.__init__ = patched_init
            Phi3Config.__emergency_patched__ = True
            print("✓ Phi-3.5 emergency patch applied!")
            
    except Exception as e:  
        print(f"⚠ Patch warning: {e}")

apply_phi3_emergency_patch()

# ==================== 导入 tinyllava 模块 ====================
def load_tinyllava_dependencies():
    """加载本地 tinyllava 依赖"""
    try:
        from tinyllava.model import load_pretrained_model
        from tinyllava.utils import disable_torch_init
        from tinyllava.data import TextPreprocess, ImagePreprocess
        from tinyllava.utils.message import Message
        from tinyllava. utils.constants import DEFAULT_IMAGE_TOKEN
        from tinyllava. utils.eval_utils import KeywordsStoppingCriteria
        
        print("✓ Loaded tinyllava dependencies from local")
        
        return {
            'load_pretrained_model': load_pretrained_model,
            'disable_torch_init': disable_torch_init,
            'TextPreprocess':  TextPreprocess,
            'ImagePreprocess': ImagePreprocess,
            'Message': Message,
            'DEFAULT_IMAGE_TOKEN': DEFAULT_IMAGE_TOKEN,
            'KeywordsStoppingCriteria': KeywordsStoppingCriteria,
        }
    except ImportError as e:
        print(f"\n❌ Error:   Cannot import tinyllava modules")
        print(f"   {e}")
        sys.exit(1)


def detect_gate_architecture(model):
    """
    检测模型的门控架构
    
    Returns:
        str: 'no_gate', 'single_gate', 'dual_gate'
    """
    # 查找 LLM
    llm = None
    if hasattr(model, 'language_model'):
        llm = model.language_model
    elif hasattr(model, 'llm'):
        llm = model.llm
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        llm = model
    
    if llm is None:
        return 'no_gate'
    
    # 检查门控类型
    has_gate_A = hasattr(llm, 'global_task_gate_A')
    has_gate_B = hasattr(llm, 'global_task_gate_B')
    has_single_gate = hasattr(llm, 'global_task_gate')
    
    if has_gate_A and has_gate_B:
        return 'dual_gate'
    elif has_single_gate:
        return 'single_gate'
    else: 
        return 'no_gate'


def visualize_gate_weights(llm, gate_type):
    """
    可视化门控权重
    
    Args: 
        llm: 语言模型实例
        gate_type: 门控类型 ('single_gate', 'dual_gate')
    """
    task_mapping = {
        'OPEN': 0,
        'CLOSED': 1
    }
    
    print(f"\n{'='*70}")
    print(f"📊 EXPERT GATE WEIGHTS")
    print(f"{'='*70}\n")
    
    if gate_type == 'single_gate':
        # 全局门控
        gate = llm.global_task_gate
        gate_device = next(gate.parameters()).device
        
        print(f"🔹 全局门控 (Single Global Gate)")
        print(f"   Device: {gate_device}")
        print(f"{'='*70}")
        
        with torch.no_grad():
            for task_name, task_id in task_mapping.items():
                task_tensor = torch.tensor([task_id], dtype=torch.long, device=gate_device)
                expert_weights = gate(task_tensor)
                weights = expert_weights[0].cpu().numpy()
                selected_expert = expert_weights[0].argmax().item()
                confidence = weights[selected_expert]
                
                print(f"\n📌 {task_name} (Task ID={task_id}):")
                print(f"   Selected Expert: Expert {selected_expert} (Confidence: {confidence:.2%})")
                print(f"   Expert Weights: {weights}")
                
                # 可视化条形图
                for i, weight in enumerate(weights):
                    bar = "█" * int(weight * 50)
                    marker = " ⭐" if i == selected_expert else ""
                    print(f"     Expert {i}:  {weight:.4f} |{bar: <50}|{marker}")
                
                # 计算熵
                entropy = -np. sum(weights * np.log(weights + 1e-10))
                max_entropy = -np.log(1.0 / len(weights))
                specialization = 1 - (entropy / max_entropy)
                
                print(f"   Entropy: {entropy:.4f} (max={max_entropy:.4f})")
                print(f"   Specialization: {specialization:.2%}")
    
    elif gate_type == 'dual_gate':
        # 双门控
        gate_A = llm.global_task_gate_A
        gate_B = llm.global_task_gate_B
        gate_A_device = next(gate_A.parameters()).device
        gate_B_device = next(gate_B.parameters()).device
        
        print(f"🔸 双门控 (Dual Gates)")
        print(f"   Gate A (gate_up_proj): {gate_A_device}")
        print(f"   Gate B (down_proj): {gate_B_device}")
        print(f"{'='*70}")
        
        with torch.no_grad():
            for task_name, task_id in task_mapping.items():
                task_tensor_A = torch.tensor([task_id], dtype=torch.long, device=gate_A_device)
                task_tensor_B = torch.tensor([task_id], dtype=torch.long, device=gate_B_device)
                
                expert_weights_A = gate_A(task_tensor_A)
                expert_weights_B = gate_B(task_tensor_B)
                
                weights_A = expert_weights_A[0].cpu().numpy()
                weights_B = expert_weights_B[0].cpu().numpy()
                
                selected_expert_A = expert_weights_A[0].argmax().item()
                selected_expert_B = expert_weights_B[0].argmax().item()
                
                confidence_A = weights_A[selected_expert_A]
                confidence_B = weights_B[selected_expert_B]
                
                print(f"\n📌 {task_name} (Task ID={task_id}):")
                
                # Gate A
                print(f"\n   🔹 Gate A (gate_up_proj):")
                print(f"      Selected Expert: Expert {selected_expert_A} (Confidence: {confidence_A:.2%})")
                print(f"      Expert Weights: {weights_A}")
                
                for i, weight in enumerate(weights_A):
                    bar = "█" * int(weight * 50)
                    marker = " ⭐" if i == selected_expert_A else ""
                    print(f"        Expert {i}: {weight:.4f} |{bar:<50}|{marker}")
                
                entropy_A = -np.sum(weights_A * np.log(weights_A + 1e-10))
                max_entropy_A = -np.log(1.0 / len(weights_A))
                specialization_A = 1 - (entropy_A / max_entropy_A)
                print(f"      Entropy: {entropy_A:.4f}, Specialization: {specialization_A:.2%}")
                
                # Gate B
                print(f"\n   🔹 Gate B (down_proj):")
                print(f"      Selected Expert: Expert {selected_expert_B} (Confidence: {confidence_B:.2%})")
                print(f"      Expert Weights: {weights_B}")
                
                for i, weight in enumerate(weights_B):
                    bar = "█" * int(weight * 50)
                    marker = " ⭐" if i == selected_expert_B else ""
                    print(f"        Expert {i}:  {weight:.4f} |{bar:<50}|{marker}")
                
                entropy_B = -np.sum(weights_B * np.log(weights_B + 1e-10))
                max_entropy_B = -np.log(1.0 / len(weights_B))
                specialization_B = 1 - (entropy_B / max_entropy_B)
                print(f"      Entropy: {entropy_B:.4f}, Specialization: {specialization_B:.2%}")
    
    print(f"\n{'='*70}\n")


def infer_task_id_from_question(question_data):
    """从问题数据推断 task_id"""
    if 'answer_type' in question_data: 
        atype = question_data['answer_type']. upper()
        if atype == 'OPEN':
            return 0
        elif atype == 'CLOSED':
            return 1
    return None


def set_task_id_to_mlp_layers(model, task_id):
    """将 task_id 设置到模型的 MLP 层"""
    if task_id is None:
        return
    
    llm = None
    if hasattr(model, 'language_model'):
        llm = model.language_model
    elif hasattr(model, 'llm'):
        llm = model.llm
    elif hasattr(model, 'model') and hasattr(model.model, 'layers'):
        llm = model
    
    if llm is None or not hasattr(llm, 'model') or not hasattr(llm. model, 'layers'):
        return
    
    if not isinstance(task_id, torch.Tensor):
        task_id = torch.tensor([task_id], dtype=torch.long)
    
    task_id = task_id.to(next(model.parameters()).device)
    
    for layer in llm.model.layers:
        if hasattr(layer, 'mlp'):
            layer.mlp._task_id = task_id


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


def load_questions(question_file):
    """加载 Med-MoE 格式的问题"""
    print(f"Loading questions from: {question_file}")
    
    with open(question_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if isinstance(data, list):
        questions = data
    elif isinstance(data, dict):
        questions = data.get('questions', data. get('data', []))
    else:
        raise ValueError(f"Unsupported format in {question_file}")
    
    print(f"✓ Loaded {len(questions)} questions")
    return questions


def extract_question_from_medmoe_format(line):
    """
    从 Med-MoE 格式中提取问题
    """
    question_id = line.get("id", line.get("question_id", 0))
    image_file = line.get("image", "")
    question_text = ""
    
    # 从 conversations 中提取
    try:
        convs = line.get("conversations", line.get("conversatons", []))
        if convs and len(convs) > 0:
            human_msg = convs[0]
            question_text = human_msg.get("value", "")
            question_text = question_text.replace("<image>", "").replace("<image>\n", "").strip()
    except:
        pass
    
    # 备用：直接字段
    if not question_text: 
        question_text = line. get("question", line.get("text", ""))
    
    answer_type = line.get("answer_type", "UNKNOWN")
    
    return question_id, image_file, question_text, answer_type


def eval_model(args):
    """Med-MoE 风格的评估"""
    
    # ============ 加载依赖 ============
    print("=" * 70)
    print("Loading TinyLlava dependencies...")
    print("=" * 70)
    
    deps = load_tinyllava_dependencies()
    load_pretrained_model = deps['load_pretrained_model']
    disable_torch_init = deps['disable_torch_init']
    TextPreprocess = deps['TextPreprocess']
    ImagePreprocess = deps['ImagePreprocess']
    Message = deps['Message']
    DEFAULT_IMAGE_TOKEN = deps['DEFAULT_IMAGE_TOKEN']
    KeywordsStoppingCriteria = deps['KeywordsStoppingCriteria']
    
    # ============ 加载模型 ============
    print(f"\nLoading model from: {args. model_path}")
    disable_torch_init()
    
    model, tokenizer, image_processor_raw, context_len = load_pretrained_model(args.model_path)
    
    # ✅ 检测门控类型
    gate_type = detect_gate_architecture(model)
    
    print(f"\n{'='*70}")
    print(f"🔍 Detected Model Architecture: {gate_type. upper().replace('_', ' ')}")
    print(f"{'='*70}")
    
    if gate_type == 'dual_gate':
        llm = model.language_model if hasattr(model, 'language_model') else model.llm
        gate_A_params = sum(p.numel() for p in llm.global_task_gate_A.parameters())
        gate_B_params = sum(p.numel() for p in llm.global_task_gate_B.parameters())
        print(f"  ✓ 双门控架构 (Dual Gate Architecture)")
        print(f"    - Gate A (gate_up_proj): {gate_A_params: ,} params")
        print(f"    - Gate B (down_proj): {gate_B_params:,} params")
        
        # ✅ 可视化双门控权重
        visualize_gate_weights(llm, gate_type)
        
    elif gate_type == 'single_gate':
        llm = model.language_model if hasattr(model, 'language_model') else model.llm
        gate_params = sum(p.numel() for p in llm.global_task_gate.parameters())
        print(f"  ✓ 全局门控架构 (Single Global Gate Architecture)")
        print(f"    - Gate params: {gate_params:,}")
        
        # ✅ 可视化全局门控权重
        visualize_gate_weights(llm, gate_type)
        
    else:
        print(f"  ✓ 普通 LLM (Standard Language Model)")
        print(f"  ℹ No expert routing mechanism")
    
    print(f"{'='*70}\n")
    
    # 转换精度
    print("Converting model to float32...")
    for param in model.parameters():
        if param.dtype == torch.float16:
            param.data = param.data. to(torch.float32)
    
    model.cuda()
    model.eval()
    
    # 初始化处理器
    text_processor = TextPreprocess(tokenizer, args.conv_mode)
    image_processor = ImagePreprocess(image_processor_raw, model.config)
    
    print(f"✓ Model loaded successfully")
    print(f"  - Conv mode: {args.conv_mode}")
    print(f"  - Context length: {context_len}")
    print(f"  - Gate type: {gate_type}")
    
    # ============ 加载数据 ============
    questions = load_questions(args.question_file)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    
    print(f"\n{'=' * 70}")
    print(f"Processing chunk {args.chunk_idx}/{args.num_chunks}:    {len(questions)} questions")
    print(f"{'=' * 70}\n")
    
    # ============ 准备输出 ============
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path. dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    
    # 统计信息
    stats = {"closed":  0, "open": 0, "skipped": 0, "task_id_used": 0}
    
    # ============ 评估循环 ============
    for idx, line in enumerate(tqdm(questions, desc="Evaluating")):
        # 使用 Med-MoE 格式提取
        question_id, image_file, question_text, answer_type = extract_question_from_medmoe_format(line)
        
        if not question_text:
            stats["skipped"] += 1
            continue
        
        # 统计
        if answer_type == "CLOSED":  
            stats["closed"] += 1
        elif answer_type == "OPEN":  
            stats["open"] += 1
        
        # ✅ 如果有门控，设置 task_id
        if gate_type in ['single_gate', 'dual_gate']:
            task_id = infer_task_id_from_question(line)
            if task_id is not None:
                set_task_id_to_mlp_layers(model, task_id)
                stats["task_id_used"] += 1
        
        # 加载图像
        try:
            image_path = os.path.join(args.image_folder, image_file)
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            stats["skipped"] += 1
            continue
        
        # 处理图像
        image_tensor = image_processor(image).unsqueeze(0).cuda()
        
        # 处理文本
        qs = DEFAULT_IMAGE_TOKEN + '\n' + question_text
        msg = Message()
        msg.add_message(qs)
        
        result = text_processor(msg. messages, mode='eval')
        input_ids = result['input_ids'].unsqueeze(0).cuda()
        
        # 停止条件
        stop_str = text_processor.template.separator.apply()[1]
        stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
        
        # 生成
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else 1.0,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )
        
        # 解码
        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]. strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)].strip()
        
        # Med-MoE 输出格式
        ans_file.write(json.dumps({
            "question_id": question_id,
            "prompt": question_text,
            "text": outputs,
            "model_id": os.path.basename(args.model_path),
            "answer_type": answer_type,
        }) + "\n")
        ans_file.flush()
    
    ans_file.close()
    
    # 输出统计信息
    print(f"\n{'=' * 70}")
    print(f"✓ Chunk {args.chunk_idx} completed")
    print(f"  Results:    {answers_file}")
    print(f"  Statistics:")
    print(f"    - CLOSED questions: {stats['closed']}")
    print(f"    - OPEN questions:     {stats['open']}")
    if gate_type in ['single_gate', 'dual_gate']:
        print(f"    - Task ID used:     {stats['task_id_used']}")
    print(f"    - Skipped:          {stats['skipped']}")
    print(f"    - Total processed:  {stats['closed'] + stats['open']}")
    print(f"{'=' * 70}")


if __name__ == "__main__":  
    parser = argparse.ArgumentParser(description="Evaluate TinyLlava on Med-MoE datasets (supports all gate types)")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="phi-3")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    
    args = parser.parse_args()
    eval_model(args)