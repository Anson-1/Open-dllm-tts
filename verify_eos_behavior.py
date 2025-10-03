#!/usr/bin/env python3
"""
Script to verify that EOS (End of Sequence) stopping behavior is working correctly
in the diffusion generation process.

This script tests:
1. Generation with early_stopping=True (should truncate after EOS)
2. Generation with early_stopping=False (should continue past EOS)
3. Comparison of raw tokens vs decoded output  
4. Verification that EOS tokens are properly detected and handled
"""

import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def load_model_and_tokenizer():
    """Load the model and tokenizer"""
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained(
        'fredzzp/open-dcoder-0.5B', 
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True
    )
    model = model.cuda().eval()
    return model, tokenizer

def test_eos_stopping(model, tokenizer, prompt, early_stopping=True):
    """Test generation with specified early_stopping setting"""
    
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=100,  # Enough tokens to potentially go past EOS
        steps=64,
        temperature=0.5,
        top_k=50,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=early_stopping  # This is what we're testing
    )
    
    print(f"\n{'='*60}")
    print(f"Testing with early_stopping = {early_stopping}")
    print(f"{'='*60}")
    print(f"Prompt: {prompt}")
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )
    
    # Extract generated tokens (excluding prompt)
    prompt_len = input_ids.shape[1]
    full_sequence = outputs.sequences[0]
    generated_ids = full_sequence[prompt_len:]
    
    # Convert to tokens for analysis
    generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)
    
    # Find EOS token positions
    eos_positions = []
    for i, token_id in enumerate(generated_ids):
        if token_id == tokenizer.eos_token_id:
            eos_positions.append(i)
    
    # Count different token types
    mask_count = sum(1 for token in generated_tokens if token == '<M>')
    eos_count = len(eos_positions)
    actual_content_count = len([t for t in generated_tokens if t not in ['<M>', '<|endoftext|>']])
    
    print(f"\nGeneration Statistics:")
    print(f"- Total generated tokens: {len(generated_tokens)}")
    print(f"- EOS tokens found: {eos_count} at positions: {eos_positions}")
    print(f"- Mask tokens: {mask_count}")
    print(f"- Actual content tokens: {actual_content_count}")
    
    # Show first few and last few tokens
    print(f"\nFirst 10 tokens: {generated_tokens[:10]}")
    print(f"Last 10 tokens: {generated_tokens[-10:]}")
    
    # Show tokens around EOS (if any)
    if eos_positions:
        first_eos_pos = eos_positions[0]
        start_idx = max(0, first_eos_pos - 3)
        end_idx = min(len(generated_tokens), first_eos_pos + 7)
        print(f"Tokens around first EOS (pos {first_eos_pos}): {generated_tokens[start_idx:end_idx]}")
    
    # Decode the output
    decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    decoded_with_special = tokenizer.decode(generated_ids, skip_special_tokens=False)
    
    print(f"\nDecoded output (skip_special_tokens=True):")
    print(f"'{decoded_text}'")
    print(f"\nDecoded output (with special tokens):")
    print(f"'{decoded_with_special[:200]}{'...' if len(decoded_with_special) > 200 else ''}'")
    
    return {
        'early_stopping': early_stopping,
        'total_tokens': len(generated_tokens),
        'eos_count': eos_count,
        'eos_positions': eos_positions,
        'mask_count': mask_count,
        'actual_content_count': actual_content_count,
        'decoded_text': decoded_text,
        'tokens_after_first_eos': len(generated_tokens) - eos_positions[0] - 1 if eos_positions else 0
    }

@torch.no_grad()
def main():
    """Main test function"""
    model, tokenizer = load_model_and_tokenizer()
    
    # Test prompt that should naturally end with EOS
    test_prompt = "def hello():"
    
    print(f"EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
    print(f"Mask token: '{tokenizer.mask_token}' (ID: {tokenizer.mask_token_id})")
    
    # Test both scenarios
    results_with_stopping = test_eos_stopping(model, tokenizer, test_prompt, early_stopping=True)
    results_without_stopping = test_eos_stopping(model, tokenizer, test_prompt, early_stopping=False)
    
    # Compare results
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    print(f"With early_stopping=True:")
    print(f"  - Tokens after first EOS: {results_with_stopping['tokens_after_first_eos']}")
    print(f"  - Mask tokens: {results_with_stopping['mask_count']}")
    print(f"  - Actual content tokens: {results_with_stopping['actual_content_count']}")
    
    print(f"\nWith early_stopping=False:")
    print(f"  - Tokens after first EOS: {results_without_stopping['tokens_after_first_eos']}")
    print(f"  - Mask tokens: {results_without_stopping['mask_count']}")
    print(f"  - Actual content tokens: {results_without_stopping['actual_content_count']}")
    
    # Verify the fix is working
    print(f"\n{'='*60}")
    print("VERIFICATION")
    print(f"{'='*60}")
    
    if results_with_stopping['eos_positions']:
        tokens_after_eos_with_stopping = results_with_stopping['tokens_after_first_eos']
        tokens_after_eos_without_stopping = results_without_stopping['tokens_after_first_eos']
        
        if tokens_after_eos_with_stopping <= tokens_after_eos_without_stopping:
            print("✅ SUCCESS: early_stopping=True produces fewer/same tokens after EOS")
            
            # Simple verification: check if most tokens after EOS are mask tokens
            with_stopping_tokens = tokenizer.convert_ids_to_tokens(
                model.diffusion_generate(
                    inputs=tokenizer(test_prompt, return_tensors='pt').input_ids.cuda(),
                    generation_config=MDMGenerationConfig(
                        mask_token_id=tokenizer.mask_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        max_new_tokens=100,
                        steps=64,
                        early_stopping=True,
                        return_dict_in_generate=True
                    )
                ).sequences[0][len(tokenizer(test_prompt, return_tensors='pt').input_ids[0]):]
            )
            
            eos_found = False
            mask_tokens_after_eos = 0
            total_tokens_after_eos = 0
            
            for token in with_stopping_tokens:
                if token == '<|endoftext|>':
                    eos_found = True
                elif eos_found:
                    total_tokens_after_eos += 1
                    if token == '<M>':
                        mask_tokens_after_eos += 1
            
            if total_tokens_after_eos > 0:
                mask_ratio = mask_tokens_after_eos / total_tokens_after_eos
                print(f"✅ Tokens after EOS are {mask_ratio:.1%} mask tokens ({mask_tokens_after_eos}/{total_tokens_after_eos})")
                if mask_ratio >= 0.8:  # Most should be mask tokens
                    print("✅ SUCCESS: Post-processing correctly replaced tokens after EOS with mask tokens")
                else:
                    print("⚠️  WARNING: Expected more mask tokens after EOS")
            else:
                print("✅ PERFECT: No tokens generated after EOS")
                
        else:
            print("❌ FAILURE: early_stopping=True should not produce more tokens after EOS")
    else:
        print("⚠️  No EOS token found in either test - this might indicate a different issue")

if __name__ == "__main__":
    main()
