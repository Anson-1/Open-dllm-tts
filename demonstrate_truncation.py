import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def demonstrate_truncation_behavior():
    """Demonstrate what happens when early_stopping=True and EOS appears in middle"""
    
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    model = Qwen2ForCausalLM.from_pretrained('fredzzp/open-dcoder-0.5B', torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.cuda().eval()
    
    prompt = "def hello():"
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.cuda()
    
    print("Demonstrating EOS Truncation Behavior")
    print("=" * 70)
    print(f"Prompt: {tokenizer.decode(input_ids[0])}")
    print()
    
    # Generate with early_stopping=True to get a sequence
    config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=50,
        steps=60,
        temperature=0.6,
        top_k=30,
        alg='origin',
        num_return_sequences=1,
        return_dict_in_generate=True,
        early_stopping=True
    )
    
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=config
        )
    
    prompt_len = input_ids.shape[1]
    original_sequence = outputs.sequences[0][prompt_len:]
    
    print("STEP 1: Original Generated Sequence")
    print("-" * 40)
    print(f"Length: {len(original_sequence)} tokens")
    
    # Find where EOS naturally occurs
    original_eos_pos = None
    for i, token_id in enumerate(original_sequence):
        if token_id == tokenizer.eos_token_id:
            original_eos_pos = i
            break
    
    if original_eos_pos is not None:
        print(f"Natural EOS found at position: {original_eos_pos}")
    else:
        print("No natural EOS found")
    
    print()
    print("STEP 2: Artificially Move EOS to Middle + Add Extra Tokens")
    print("-" * 40)
    
    # Create a modified sequence with EOS in the middle and extra tokens after
    if len(original_sequence) > 10:
        # Take first 15 tokens, add EOS, then add some extra tokens
        modified_sequence = original_sequence[:15].clone()
        
        # Add EOS at position 15
        eos_tensor = torch.tensor([tokenizer.eos_token_id], device=original_sequence.device, dtype=original_sequence.dtype)
        
        # Add some random tokens after EOS (simulating what would happen without truncation)
        extra_tokens = original_sequence[15:25]  # Take some tokens from later in sequence
        
        # Combine: [first_15_tokens] + [EOS] + [extra_tokens] + [padding_to_50]
        modified_sequence = torch.cat([
            modified_sequence,     # First 15 tokens
            eos_tensor,           # EOS at position 15
            extra_tokens          # Extra tokens after EOS
        ])
        
        # Pad to original length with mask tokens
        if len(modified_sequence) < len(original_sequence):
            padding_length = len(original_sequence) - len(modified_sequence)
            mask_padding = torch.full((padding_length,), tokenizer.mask_token_id, 
                                    device=original_sequence.device, dtype=original_sequence.dtype)
            modified_sequence = torch.cat([modified_sequence, mask_padding])
        elif len(modified_sequence) > len(original_sequence):
            modified_sequence = modified_sequence[:len(original_sequence)]
            
        print(f"Modified sequence length: {len(modified_sequence)}")
        print(f"EOS artificially placed at position: 15")
        print(f"Extra tokens after EOS: {len(extra_tokens)}")
        
        print()
        print("STEP 3: Apply Truncation Function")
        print("-" * 40)
        
        # Apply the truncation function
        modified_batch = modified_sequence.unsqueeze(0)  # Add batch dimension
        
        # Test the _truncate_after_eos function
        from veomni.models.transformers.qwen2.generation_utils import MDMGenerationMixin
        class MockModel(MDMGenerationMixin):
            pass
        mock_model = MockModel()
        
        truncated_batch = mock_model._truncate_after_eos(
            modified_batch, tokenizer.eos_token_id, tokenizer.mask_token_id
        )
        truncated_sequence = truncated_batch[0]
        
        print("BEFORE truncation:")
        tokens_before = tokenizer.convert_ids_to_tokens(modified_sequence)
        for i in range(10, 30):  # Show around EOS area
            if i < len(tokens_before):
                token_id = modified_sequence[i].item()
                token_str = tokens_before[i]
                marker = ""
                if token_id == tokenizer.eos_token_id:
                    marker = " <<<< EOS"
                elif token_id == tokenizer.mask_token_id:
                    marker = " <<<< MASK"
                print(f"  {i:2d}: {token_str:15} (ID: {token_id}){marker}")
        
        print()
        print("AFTER truncation:")
        tokens_after = tokenizer.convert_ids_to_tokens(truncated_sequence)
        for i in range(10, 30):  # Show around EOS area
            if i < len(tokens_after):
                token_id = truncated_sequence[i].item()
                token_str = tokens_after[i]
                marker = ""
                if token_id == tokenizer.eos_token_id:
                    marker = " <<<< EOS"
                elif token_id == tokenizer.mask_token_id:
                    marker = " <<<< MASK"
                print(f"  {i:2d}: {token_str:15} (ID: {token_id}){marker}")
        
        # Analysis
        print()
        print("ANALYSIS:")
        print("-" * 40)
        
        # Count tokens after EOS
        eos_pos = 15
        tokens_after_eos_before = len(modified_sequence) - eos_pos - 1
        tokens_after_eos_after = len(truncated_sequence) - eos_pos - 1
        
        mask_after_eos_before = sum(1 for i in range(eos_pos + 1, len(modified_sequence)) 
                                  if modified_sequence[i] == tokenizer.mask_token_id)
        mask_after_eos_after = sum(1 for i in range(eos_pos + 1, len(truncated_sequence)) 
                                 if truncated_sequence[i] == tokenizer.mask_token_id)
        
        other_after_eos_before = tokens_after_eos_before - mask_after_eos_before
        other_after_eos_after = tokens_after_eos_after - mask_after_eos_after
        
        print(f"EOS position: {eos_pos}")
        print(f"Before truncation - Tokens after EOS: {tokens_after_eos_before}")
        print(f"  - Mask tokens: {mask_after_eos_before}")
        print(f"  - Other tokens: {other_after_eos_before}")
        print(f"After truncation - Tokens after EOS: {tokens_after_eos_after}")
        print(f"  - Mask tokens: {mask_after_eos_after}")
        print(f"  - Other tokens: {other_after_eos_after}")
        
        if other_after_eos_after == 0 and other_after_eos_before > 0:
            print("\n✅ SUCCESS: Truncation converted all non-mask tokens after EOS to mask tokens!")
        elif other_after_eos_before == 0:
            print("\n✅ No non-mask tokens were present after EOS to begin with")
        else:
            print(f"\n❌ ISSUE: Still {other_after_eos_after} non-mask tokens after EOS")
            
        # Show decoded comparison
        print()
        print("DECODED COMPARISON:")
        print("-" * 40)
        print("Before truncation:")
        print(repr(tokenizer.decode(modified_sequence[:eos_pos+1], skip_special_tokens=True)))
        print("After truncation (up to EOS):")  
        print(repr(tokenizer.decode(truncated_sequence[:eos_pos+1], skip_special_tokens=True)))

if __name__ == "__main__":
    demonstrate_truncation_behavior()