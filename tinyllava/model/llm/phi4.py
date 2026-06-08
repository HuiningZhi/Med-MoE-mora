# from transformers import PhiForCausalLM, AutoTokenizer

# from . import register_llm

# @register_llm('phi')
# def return_phiclass():
#     def tokenizer_and_post_load(tokenizer):
#         tokenizer.pad_token = tokenizer.unk_token
#         return tokenizer
#     return (PhiForCausalLM, (AutoTokenizer, tokenizer_and_post_load))


from transformers import AutoModelForCausalLM, AutoTokenizer
# The LLM you want to add along with its corresponding tokenizer.

from . import register_llm

# Add GemmaForCausalLM along with its corresponding tokenizer and handle special tokens.
@register_llm('phi4')
@register_llm('phi-4')
@register_llm('Phi-4')
@register_llm('PHI-4')
@register_llm('Phi4')
@register_llm('phi_4')
@register_llm('microsoft/phi-4')
def return_gemmaclass(): 
    def tokenizer_and_post_load(tokenizer):
        tokenizer.unk_token = tokenizer.pad_token
        return tokenizer
    return (AutoModelForCausalLM, (AutoTokenizer, tokenizer_and_post_load))