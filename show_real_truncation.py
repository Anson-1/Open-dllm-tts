import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationMixin

def show_real_truncation():
    """Show truncation working with actual content tokens after EOS"""
    
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    
    print("Real Truncation Demonstration")
    print("=" * 50)
    
    # Create a sequence with EOS in middle and REAL content after
    tokens_before_eos = ["def", "hello", "(", "):", "\n", "    print", "(", "'hi'", ")"]
    eos_token = "<|endoftext|>"
    tokens_after_eos = ["unwanted", "extra", "code", "that", "should", "be", "masked"]
    
    # Build the sequence
    all_tokens = tokens_before_eos + [eos_token] + tokens_after_eos
    
    # Convert to IDs
    token_ids = []
    for token in all_tokens:
        if token == "<|endoftext|>":
            token_ids.append(tokenizer.eos_token_id)
        else:
            # Get token ID (simplified - just taking first subtoken)
            encoded = tokenizer.encode(token, add_special_tokens=False)
            if encoded:
                token_ids.append(encoded[0])
    
    # Create tensor
    original_sequence = torch.tensor([token_ids], dtype=torch.long)
    
    print("BEFORE Truncation:")
    print("-" * 30)
    
    for i, (token, token_id) in enumerate(zip(all_tokens, token_ids)):
        marker = ""
        if token_id == tokenizer.eos_token_id:
            marker = " <<<< EOS"
        print(f"  {i:2d}: {token:15} (ID: {token_id}){marker}")
    
    eos_pos = len(tokens_before_eos)  # Position of EOS
    tokens_after_eos_count = len(tokens_after_eos)
    
    print(f"\nEOS at position: {eos_pos}")
    print(f"Tokens after EOS: {tokens_after_eos_count} (all are content tokens)")
    
    # Apply truncation
    class MockModel(MDMGenerationMixin):
        pass
    mock_model = MockModel()
    
    truncated_sequence = mock_model._truncate_after_eos(
        original_sequence, tokenizer.eos_token_id, tokenizer.mask_token_id
    )
    
    print("\nAFTER Truncation:")
    print("-" * 30)
    
    truncated_tokens = tokenizer.convert_ids_to_tokens(truncated_sequence[0])
    
    for i, token_id in enumerate(truncated_sequence[0]):
        token_str = truncated_tokens[i]
        marker = ""
        if token_id == tokenizer.eos_token_id:
            marker = " <<<< EOS"
        elif token_id == tokenizer.mask_token_id:
            marker = " <<<< MASK"
        print(f"  {i:2d}: {token_str:15} (ID: {token_id.item()}){marker}")
    
    # Analysis
    print("\nTRUNCATION ANALYSIS:")
    print("-" * 30)
    
    mask_after_eos = sum(1 for i in range(eos_pos + 1, len(truncated_sequence[0])) 
                        if truncated_sequence[0][i] == tokenizer.mask_token_id)
    other_after_eos = len(truncated_sequence[0]) - eos_pos - 1 - mask_after_eos
    
    print(f"EOS position: {eos_pos}")
    print(f"Original tokens after EOS: {tokens_after_eos_count} (content)")
    print(f"After truncation:")
    print(f"  - Mask tokens: {mask_after_eos}")
    print(f"  - Other tokens: {other_after_eos}")
    
    if other_after_eos == 0 and mask_after_eos == tokens_after_eos_count:
        print("\n✅ SUCCESS: All content tokens after EOS converted to mask tokens!")
    else:
        print(f"\n❌ ISSUE: Truncation didn't work as expected")
    
    # Show decoded comparison
    print("\nDECODED RESULTS:")
    print("-" * 30)
    
    original_decoded = tokenizer.decode(original_sequence[0], skip_special_tokens=False)
    truncated_decoded = tokenizer.decode(truncated_sequence[0], skip_special_tokens=False)
    
    print("Original (with unwanted content after EOS):")
    print(repr(original_decoded))
    
    print("\nTruncated (clean - only content up to EOS):")
    print(repr(truncated_decoded))
    
    print("\nTruncated (skip special tokens - user sees this):")
    truncated_clean = tokenizer.decode(truncated_sequence[0], skip_special_tokens=True)
    print(repr(truncated_clean))

if __name__ == "__main__":
    show_real_truncation()