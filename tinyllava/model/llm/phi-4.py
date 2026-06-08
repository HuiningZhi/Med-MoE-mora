from transformers import AutoTokenizer, AutoModelForCausalLM
from . import register_llm

@register_llm('phi‑4‑mini‑reasoning')
def return_gemmaclass():
    def tokenizer_and_post_load(tokenizer):
        # 根据需要处理 tokenizer 的特殊 token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    return (AutoModelForCausalLM, (AutoTokenizer, tokenizer_and_post_load))


# @register_llm('phi-3')
# def return_gemmaclass():
#     def tokenizer_and_post_load(tokenizer):
#         tokenizer.unk_token = tokenizer.pad_token
#         return tokenizer
#     return (Phi3ForCausalLM, (AutoTokenizer, tokenizer_and_post_load))