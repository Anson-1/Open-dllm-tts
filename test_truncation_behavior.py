import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def test_early_stopping_truncation():
    """Test if early_stopping=True replaces tokens after EOS with mask tokens"""
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    
    prompt = "print('hello')"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    print("Testing Early Stopping Truncation Behavior")
    print("=" * 60)
    print(f"Prompt: {tokenizer.decode(input_ids[0])}")
    print()
    
    # Test 1: early_stopping=False
    print("TEST 1: early_stopping=False")
    print("-" * 30)
    
    config_false = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=100,  # Same as true test
        steps=40,            # Same steps
        temperature=0.8,     # Same temperature
        top_k=10,            # Same top_k
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=False  # NO early stopping or truncation
    )
    
    with torch.no_grad():
        outputs_false = model.diffusion_generate(
            inputs=input_ids,
            generation_config=config_false
        )
    
    prompt_len = input_ids.shape[1]
    generated_ids_false = outputs_false.sequences[0][prompt_len:]
    generated_tokens_false = tokenizer.convert_ids_to_tokens(generated_ids_false)
    
    # Find EOS position
    eos_pos_false = None
    for i, token_id in enumerate(generated_ids_false):
        if token_id == tokenizer.eos_token_id:
            eos_pos_false = i
            break
    
    print(f"Generated {len(generated_ids_false)} tokens")
    if eos_pos_false is not None:
        print(f"EOS found at position: {eos_pos_false}")
        tokens_after_eos = len(generated_ids_false) - eos_pos_false - 1
        mask_after_eos = sum(1 for i in range(eos_pos_false + 1, len(generated_ids_false)) 
                            if generated_ids_false[i] == tokenizer.mask_token_id)
        print(f"Tokens after EOS: {tokens_after_eos}")
        print(f"Mask tokens after EOS: {mask_after_eos}")
        
        # Show tokens around EOS
        start = max(0, eos_pos_false - 3)
        end = min(len(generated_ids_false), eos_pos_false + 7)
        print("\nTokens around EOS:")
        for i in range(start, end):
            token_id = generated_ids_false[i].item()
            token_str = generated_tokens_false[i]
            marker = ""
            if token_id == tokenizer.eos_token_id:
                marker = " <<<< EOS"
            elif token_id == tokenizer.mask_token_id:
                marker = " <<<< MASK"
            print(f"  {i:2d}: {token_str:15} (ID: {token_id}){marker}")
    else:
        print("No EOS found")
    
    print("\n" + "=" * 60)
    
    # Test 2: early_stopping=True
    print("TEST 2: early_stopping=True")
    print("-" * 30)
    
    config_true = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=100,  # Larger sequence to force EOS in middle
        steps=40,            # Fewer steps to encourage earlier EOS
        temperature=0.8,     # Higher temperature for more variability  
        top_k=10,            # Lower top_k to make EOS more likely
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True  # WITH early stopping
    )
    
    with torch.no_grad():
        outputs_true = model.diffusion_generate(
            inputs=input_ids,
            generation_config=config_true
        )
    
    generated_ids_true = outputs_true.sequences[0][prompt_len:]
    generated_tokens_true = tokenizer.convert_ids_to_tokens(generated_ids_true)
    
    # Find EOS position
    eos_pos_true = None
    for i, token_id in enumerate(generated_ids_true):
        if token_id == tokenizer.eos_token_id:
            eos_pos_true = i
            break
    
    print(f"Generated {len(generated_ids_true)} tokens")
    if eos_pos_true is not None:
        print(f"EOS found at position: {eos_pos_true}")
        tokens_after_eos = len(generated_ids_true) - eos_pos_true - 1
        mask_after_eos = sum(1 for i in range(eos_pos_true + 1, len(generated_ids_true)) 
                            if generated_ids_true[i] == tokenizer.mask_token_id)
        other_after_eos = tokens_after_eos - mask_after_eos
        print(f"Tokens after EOS: {tokens_after_eos}")
        print(f"Mask tokens after EOS: {mask_after_eos}")
        print(f"Other tokens after EOS: {other_after_eos}")
        
        # Show tokens around EOS
        start = max(0, eos_pos_true - 3)
        end = min(len(generated_ids_true), eos_pos_true + 7)
        print("\nTokens around EOS:")
        for i in range(start, end):
            token_id = generated_ids_true[i].item()
            token_str = generated_tokens_true[i]
            marker = ""
            if token_id == tokenizer.eos_token_id:
                marker = " <<<< EOS"
            elif token_id == tokenizer.mask_token_id:
                marker = " <<<< MASK"
            print(f"  {i:2d}: {token_str:15} (ID: {token_id}){marker}")
        
        # Result
        if other_after_eos == 0 and mask_after_eos > 0:
            print(f"\n✅ SUCCESS: All {mask_after_eos} tokens after EOS are mask tokens!")
        elif tokens_after_eos == 0:
            print(f"\n✅ SUCCESS: EOS is at the end, no truncation needed")
        else:
            print(f"\n❌ ISSUE: {other_after_eos} non-mask tokens found after EOS")
            
    else:
        print("No EOS found")
    
    print("\n" + "=" * 60)
    print("COMPARISON:")
    if eos_pos_false is not None and eos_pos_true is not None:
        print(f"Without early_stopping: EOS at {eos_pos_false}")
        print(f"With early_stopping:    EOS at {eos_pos_true}")
        print("This demonstrates the truncation behavior when early_stopping=True")

if __name__ == "__main__":
    test_early_stopping_truncation()