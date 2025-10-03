import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def test_eos_truncation():
    """Test what happens when we artificially place EOS in the middle of a sequence"""
    tokenizer = AutoTokenizer.from_pretrained('fredzzp/open-dcoder-0.5B', trust_remote_code=True)
    
    print("Testing EOS truncation behavior...")
    print("=" * 60)
    
    # Create a test sequence with EOS in the middle
    test_tokens = [
        "def", "hello", "(", "):", "\n", 
        "    print", "(", "'Hello", "')", "\n",
        "<|endoftext|>",  # EOS in the middle
        "unwanted", "tokens", "after", "eos", "that", "should", "be", "removed"
    ]
    
    # Convert to token IDs
    token_ids = []
    for token in test_tokens:
        if token == "<|endoftext|>":
            token_ids.append(tokenizer.eos_token_id)
        else:
            # Tokenize each piece and take the first token
            ids = tokenizer.encode(token, add_special_tokens=False)
            if ids:
                token_ids.append(ids[0])
    
    # Create tensor
    x = torch.tensor([token_ids], dtype=torch.long)
    
    print("Original sequence:")
    for i, (token, token_id) in enumerate(zip(test_tokens, token_ids)):
        marker = " <<<< EOS" if token == "<|endoftext|>" else ""
        print(f"  {i:2d}: {token:15} (ID: {token_id}){marker}")
    
    print(f"\nOriginal decoded: {tokenizer.decode(x[0], skip_special_tokens=False)}")
    
    # Test the truncation function
    from veomni.models.transformers.qwen2.generation_utils import MDMGenerationMixin
    
    # Create a mock class to access the truncation method
    class MockModel(MDMGenerationMixin):
        pass
    
    mock_model = MockModel()
    
    # Apply truncation
    truncated_x = mock_model._truncate_after_eos(x, tokenizer.eos_token_id, tokenizer.mask_token_id)
    
    print("\nAfter truncation:")
    truncated_tokens = tokenizer.convert_ids_to_tokens(truncated_x[0])
    for i, (token_id, token) in enumerate(zip(truncated_x[0], truncated_tokens)):
        marker = " <<<< EOS" if token_id == tokenizer.eos_token_id else ""
        marker += " <<<< MASK" if token_id == tokenizer.mask_token_id else ""
        print(f"  {i:2d}: {token:15} (ID: {token_id.item()}){marker}")
    
    print(f"\nTruncated decoded: {tokenizer.decode(truncated_x[0], skip_special_tokens=False)}")
    print(f"Truncated decoded (no special): {tokenizer.decode(truncated_x[0], skip_special_tokens=True)}")
    
    # Find EOS position
    eos_pos = None
    for i, token_id in enumerate(truncated_x[0]):
        if token_id == tokenizer.eos_token_id:
            eos_pos = i
            break
    
    if eos_pos is not None:
        tokens_after_eos = len(truncated_x[0]) - eos_pos - 1
        mask_tokens_after_eos = sum(1 for token_id in truncated_x[0][eos_pos+1:] if token_id == tokenizer.mask_token_id)
        other_tokens_after_eos = tokens_after_eos - mask_tokens_after_eos
        
        print(f"\nAnalysis:")
        print(f"- EOS found at position: {eos_pos}")
        print(f"- Total tokens after EOS: {tokens_after_eos}")
        print(f"- Mask tokens after EOS: {mask_tokens_after_eos}")
        print(f"- Other tokens after EOS: {other_tokens_after_eos}")
        
        if other_tokens_after_eos == 0:
            print("✅ SUCCESS: All tokens after EOS are mask tokens")
        else:
            print("❌ ISSUE: Some non-mask tokens remain after EOS")

if __name__ == "__main__":
    test_eos_truncation()