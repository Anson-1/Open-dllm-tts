import torch
from transformers import AutoTokenizer
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

# 1. Define paths and parameters
model_path = "fredzzp/open-dcoder-0.5B"
tokenizer_path = model_path
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Load Tokenizer and Model
print(f"Loading tokenizer from {tokenizer_path}...")
tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
print(f"Loading model from {model_path}...")
model = Qwen2ForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)
model = model.to(device).eval()

# Set the mask token if not already set
if tokenizer.mask_token is None:
    tokenizer.add_special_tokens({'mask_token': '[MASK]'}) 
    model.resize_token_embeddings(len(tokenizer))
    print("Added new [MASK] token.")

# 3. Prepare generation config and inputs
prompt = """
Write a quick sort algorithm in Python.
"""

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

# Create a generation configuration object
generation_config = MDMGenerationConfig(
    mask_token_id=tokenizer.mask_token_id,
    pad_token_id=tokenizer.eos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    max_new_tokens=128,
    steps=128,           # Back to more steps
    temperature=0.5,
    top_k=200,
    alg='origin',        # Use simpler origin algorithm instead of p2
    alg_temp=0.5,
    num_return_sequences=1,
    return_dict_in_generate=True,
    output_history=True,
    early_stopping=True,
    debug_steps=True     # Enable debug output
)

# 4. Generate text using the diffusion_generate method
print(f"\nStarting generation with debug output...")
print(f"Prompt: {tokenizer.decode(input_ids[0], skip_special_tokens=True)}")
print(f"Max steps: {generation_config.steps}")
print(f"Early stopping: {generation_config.early_stopping}")
print(f"EOS token: '{tokenizer.eos_token}' (ID: {tokenizer.eos_token_id})")
print(f"Mask token: '{tokenizer.mask_token}' (ID: {tokenizer.mask_token_id})")
print("\nDiffusion Steps:")
print("-" * 40)

with torch.no_grad():
    outputs = model.diffusion_generate(
        inputs=input_ids,
        generation_config=generation_config
    )
print("-" * 40)
print("Generation complete.")

# 5. Isolate, decode, and print the output
prompt_len = input_ids.shape[1]
generated_ids = outputs.sequences[0][prompt_len:]

# Convert generated IDs to token strings
generated_tokens = tokenizer.convert_ids_to_tokens(generated_ids)

# Decode the full text for comparison
generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

print("\n--- Prompt ---")
print(tokenizer.decode(input_ids[0], skip_special_tokens=True))

print("\n--- Generated Tokens ---")
print(generated_tokens)

print("\n--- Decoded Generated Code ---")
print(generated_text)

# 6. Detailed token analysis with truncation visualization
print("\n--- Detailed Token Analysis ---")
eos_positions = []
mask_positions = []
for i, token_id in enumerate(generated_ids):
    if token_id == tokenizer.eos_token_id:
        eos_positions.append(i)
    elif token_id == tokenizer.mask_token_id:
        mask_positions.append(i)

print(f"Total generated tokens: {len(generated_ids)}")
print(f"EOS positions: {eos_positions}")
print()

# Show detailed token breakdown around EOS
if eos_positions:
    first_eos = eos_positions[0]
    
    # Show tokens around EOS (10 before, EOS, 10 after)
    start_pos = max(0, first_eos - 10)
    end_pos = min(len(generated_ids), first_eos + 11)
    
    print("Token-by-token breakdown (around first EOS):")
    print("=" * 60)
    
    for i in range(start_pos, end_pos):
        token_id = generated_ids[i].item()
        token_str = generated_tokens[i]
        
        # Create marker for special tokens
        marker = ""
        if token_id == tokenizer.eos_token_id:
            marker = " <<<< EOS"
        elif token_id == tokenizer.mask_token_id:
            marker = " <<<< MASK"
        
        print(f"{i:3d}: {token_str:15} (ID: {token_id}){marker}")
    
    print("=" * 60)
    
    # Summary statistics
    tokens_after_eos = len(generated_ids) - first_eos - 1
    mask_after_eos = sum(1 for i in range(first_eos + 1, len(generated_ids)) if generated_ids[i] == tokenizer.mask_token_id)
    other_after_eos = tokens_after_eos - mask_after_eos
    
    print(f"\nTruncation Summary:")
    print(f"- First EOS at position: {first_eos}")
    print(f"- Total tokens after EOS: {tokens_after_eos}")
    print(f"- Mask tokens after EOS: {mask_after_eos}")
    print(f"- Other tokens after EOS: {other_after_eos}")
    
    if other_after_eos == 0:
        print("✅ SUCCESS: All tokens after EOS are mask tokens")
    else:
        print("⚠️  WARNING: Some non-mask tokens found after EOS")
        
    # Show the effect of truncation on decoded text
    print(f"\nDecoded text up to EOS:")
    text_up_to_eos = tokenizer.decode(generated_ids[:first_eos+1], skip_special_tokens=True)
    print(repr(text_up_to_eos))
    
else:
    print("No EOS token found in generated sequence")
    
    # Still show some tokens for debugging
    print("\nFirst 20 tokens:")
    print("=" * 60)
    for i in range(min(20, len(generated_ids))):
        token_id = generated_ids[i].item()
        token_str = generated_tokens[i]
        marker = " <<<< MASK" if token_id == tokenizer.mask_token_id else ""
        print(f"{i:3d}: {token_str:15} (ID: {token_id}){marker}")
    print("=" * 60)