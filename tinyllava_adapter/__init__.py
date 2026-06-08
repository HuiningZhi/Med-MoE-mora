"""
TinyLlava Model Loader for Med-MoE Evaluation
"""
import torch
import sys
import os

SIGPHI_PATH = os. environ.get('SIGPHI_PATH', None)
if SIGPHI_PATH: 
    sys.path.insert(0, SIGPHI_PATH)

def load_tinyllava_model(model_path, device='cuda'):
    """加载 SigPhi-Med 训练的 TinyLlava 模型"""
    try:
        from tinyllava. model import load_pretrained_model
        from tinyllava.utils import disable_torch_init
        from tinyllava.data import TextPreprocess, ImagePreprocess
        from tinyllava.utils.message import Message  # ✅ 修正
        from tinyllava.utils. constants import DEFAULT_IMAGE_TOKEN
        
        print(f"Loading TinyLlava model from {model_path}")
        disable_torch_init()
        
        model, tokenizer, image_processor, context_len = load_pretrained_model(model_path)
        
        # 转换精度
        for param in model.parameters():
            if param. dtype == torch.float16:
                param.data = param.data.to(torch.float32)
        
        model.to(device)
        model.eval()
        
        return model, tokenizer, image_processor
        
    except ImportError as e: 
        print(f"Error:  Cannot import SigPhi-Med modules:  {e}")
        print("Please set SIGPHI_PATH environment variable")
        raise


class TinyLlavaWrapper:
    """包装 TinyLlava 模型"""
    def __init__(self, model_path, conv_mode='phi-3', device='cuda'):
        from tinyllava.data import TextPreprocess, ImagePreprocess
        from tinyllava.utils.message import Message  # ✅ 修正
        from tinyllava.utils.constants import DEFAULT_IMAGE_TOKEN
        from tinyllava.utils.eval_utils import KeywordsStoppingCriteria
        
        self. model, self.tokenizer, self.image_processor_raw = \
            load_tinyllava_model(model_path, device)
        
        self.device = device
        self.conv_mode = conv_mode
        
        # 初始化处理器
        self.text_processor = TextPreprocess(self.tokenizer, conv_mode)
        self.image_processor = ImagePreprocess(self. image_processor_raw, self. model.config)
        
        # 保存常用常量
        self.DEFAULT_IMAGE_TOKEN = DEFAULT_IMAGE_TOKEN
        self.Message = Message
        self.KeywordsStoppingCriteria = KeywordsStoppingCriteria
        
    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)
    
    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)
    
    @property
    def config(self):
        return self. model.config