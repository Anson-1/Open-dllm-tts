import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def show_diffusion_steps():
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    
    print("Showing diffusion steps with EOS tracking...")
    print("=" * 60)
    
        # Test with a prompt that's more likely to generate EOS in the middle
    prompt = "def hello():\n    print('Hello')\n    return"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=80,  # Longer sequence to see EOS in middle
        steps=60,
        temperature=0.7,  # Higher temperature for more variety
        top_k=100,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True,
        debug_steps=True
    )
    
    print(f"Prompt: '{tokenizer.decode(input_ids[0])}'")
    print(f"Max steps: {generation_config.steps}")
    print(f"EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
    print(f"Mask token: '{tokenizer.mask_token}' (ID: {tokenizer.mask_token_id})")
    print()
    print("Diffusion Steps:")
    print("-" * 40)
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )
    
    print("-" * 40)
    print("Final Results:")
    
    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    # Find EOS positions
    eos_positions = []
    for i, token_id in enumerate(generated_ids):
        if token_id == tokenizer.eos_token_id:
            eos_positions.append(i)
    
    print(f"Generated tokens: {len(generated_ids)}")
    print(f"EOS positions: {eos_positions}")
    print(f"Generated text: '{generated_text}'")
    print(f"All tokens: {generated_tokens}")
    
    if eos_positions:
        first_eos = eos_positions[0]
        print(f"\nTokens around first EOS (pos {first_eos}):")
        start_idx = max(0, first_eos - 3)
        end_idx = min(len(generated_tokens), first_eos + 4)
        context_tokens = generated_tokens[start_idx:end_idx]
        print(f"  {context_tokens}")

if __name__ == "__main__":
    show_diffusion_steps()