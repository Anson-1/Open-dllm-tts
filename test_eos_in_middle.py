import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def test_eos_in_middle():
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    model._debug_truncation = True  # Enable debug output for truncation
    
    print("Testing EOS generation in middle of sequence...")
    print("=" * 70)
    
    # Use a simple prompt that should complete quickly
    prompt = "print('hi')"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=100,  # Long sequence
        steps=80,  # Many steps to allow EOS in middle
        temperature=0.6,
        top_k=50,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True,
        debug_steps=True
    )
    
    print(f"Prompt: '{tokenizer.decode(input_ids[0])}'")
    print(f"Max new tokens: {generation_config.max_new_tokens}")
    print(f"Max steps: {generation_config.steps}")
    print()
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )
    
    print("\n" + "=" * 70)
    print("FINAL ANALYSIS:")
    
    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    
    # Find all EOS positions
    eos_positions = []
    mask_positions = []
    for i, token_id in enumerate(generated_ids):
        if token_id == tokenizer.eos_token_id:
            eos_positions.append(i)
        elif token_id == tokenizer.mask_token_id:
            mask_positions.append(i)
    
    print(f"Generated tokens: {len(generated_ids)}")
    print(f"EOS positions: {eos_positions}")
    print(f"Mask positions: {mask_positions[:10]}{'...' if len(mask_positions) > 10 else ''}")
    
    if eos_positions:
        first_eos = eos_positions[0]
        print(f"First EOS at position: {first_eos}")
        print(f"Tokens after first EOS: {len(generated_ids) - first_eos - 1}")
        
        # Show context around first EOS
        start_idx = max(0, first_eos - 3)
        end_idx = min(len(generated_tokens), first_eos + 10)
        context_tokens = generated_tokens[start_idx:end_idx]
        print(f"Context around first EOS: {context_tokens}")
        
        # Count types of tokens after EOS
        tokens_after_eos = generated_tokens[first_eos + 1:]
        mask_count = sum(1 for t in tokens_after_eos if t == '<M>')
        eos_count = sum(1 for t in tokens_after_eos if t == '<|endoftext|>')
        other_count = len(tokens_after_eos) - mask_count - eos_count
        
        print(f"After first EOS - Mask: {mask_count}, EOS: {eos_count}, Other: {other_count}")
        
        if other_count > 0:
            print("❌ ISSUE: Non-mask/non-EOS tokens found after first EOS!")
            other_tokens = [t for t in tokens_after_eos if t not in ['<M>', '<|endoftext|>']]
            print(f"   Other tokens: {other_tokens[:5]}{'...' if len(other_tokens) > 5 else ''}")
        else:
            print("✅ SUCCESS: Only mask/EOS tokens after first EOS")
    
    # Show decoded output
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"\nDecoded text: {repr(generated_text)}")

if __name__ == "__main__":
    test_eos_in_middle()