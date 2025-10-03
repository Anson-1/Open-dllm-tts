import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def test_early_stopping():
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    
    print("Testing early stopping during diffusion process...")
    print("=" * 60)
    
    # Test with a simple prompt that should complete quickly
    prompt = "print('Hello World')"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=50,
        steps=100,  # Set high to see if it stops early
        temperature=0.5,
        top_k=50,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True
    )
    
    print(f"Prompt: {tokenizer.decode(input_ids[0])}")
    print(f"Max steps configured: {generation_config.steps}")
    print(f"Early stopping enabled: {generation_config.early_stopping}")
    print()
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )
    
    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    # Find EOS position
    eos_positions = []
    for i, token_id in enumerate(generated_ids):
        if token_id == tokenizer.eos_token_id:
            eos_positions.append(i)
    
    print("Results:")
    print(f"- Generated tokens: {len(generated_ids)}")
    print(f"- EOS positions: {eos_positions}")
    print(f"- Generated text: {repr(generated_text)}")
    print(f"- First 10 tokens: {generated_tokens[:10]}")
    
    if eos_positions:
        first_eos = eos_positions[0]
        print(f"- Tokens after first EOS: {len(generated_ids) - first_eos - 1}")
        print(f"- Mask tokens after EOS: {sum(1 for t in generated_tokens[first_eos+1:] if t == '<M>')}")

if __name__ == "__main__":
    test_early_stopping()