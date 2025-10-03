# check_padding_behavior.py

import torch
from transformers import AutoTokenizer
# Import your custom model class directly
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
# Import the custom generation config
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

def check_padding():
    """
    This script checks the behavior of the diffusion model after generating
    the primary content to see if it generates padding tokens.
    """
    # 1. Define paths and parameters from sample.py
    model_path = "fredzzp/open-dcoder-0.5B"
    tokenizer_path = model_path
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Using device: {device} ---")

    # 2. Load Tokenizer and Model
    print(f"--- Loading tokenizer from: {tokenizer_path} ---")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    print(f"--- Loading model from: {model_path} ---")
    model = Qwen2ForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model = model.to(device).eval()

    # 3. Set crucial special tokens
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({'mask_token': '[MASK]'}) 
        model.resize_token_embeddings(len(tokenizer))
        print("Added new [MASK] token.")
    
    # Use eos_token as pad_token if pad_token is not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to eos_token: '{tokenizer.pad_token}'")

    # 4. Prepare a simple prompt and a long max_new_tokens
    prompt = "Write a Python function that adds two numbers."
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    
    # Set max_new_tokens to be much longer than the expected answer
    max_new_tokens_to_generate = 100 

    print(f"\n--- Prompt: '{prompt}' ---")
    print(f"--- Generating up to {max_new_tokens_to_generate} tokens to check for padding ---")

    # 5. Prepare generation config
    generation_config = MDMGenerationConfig(
        mask_token_id=tokenizer.mask_token_id,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens_to_generate,
        steps=128,
        temperature=0.5,
        top_k=200,
        alg='p2',
        alg_temp=0.5,
        num_return_sequences=1,
        return_dict_in_generate=True,
    )

    # 6. Generate text using the diffusion_generate method
    with torch.no_grad():
        outputs = model.diffusion_generate(
            inputs=input_ids,
            generation_config=generation_config
        )

    # 7. Analyze the generated sequence
    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0][prompt_len:]

    # Find the first occurrence of the end-of-sequence token
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    
    eos_positions = (generated_ids == eos_token_id).nonzero(as_tuple=True)[0]

    print("\n--- Analysis of Generated Tokens ---")
    if len(eos_positions) > 0:
        first_eos_pos = eos_positions[0].item()
        print(f"Found an End-of-Sequence token at position: {first_eos_pos}")

        # Decode the main content (before the first EOS)
        main_content_ids = generated_ids[:first_eos_pos]
        main_content_text = tokenizer.decode(main_content_ids, skip_special_tokens=True)
        print("\n--- Generated Main Content ---")
        print(main_content_text)

        # Analyze the tokens *after* the first EOS
        tokens_after_eos = generated_ids[first_eos_pos + 1:]
        
        print(f"\n--- Analyzing the {len(tokens_after_eos)} tokens after the first EOS token... ---")

        if len(tokens_after_eos) > 0:
            # Check if all subsequent tokens are padding tokens
            are_all_padding = (tokens_after_eos == pad_token_id).all().item()
            
            if are_all_padding:
                print(f"Result: SUCCESS! All tokens after the EOS token are padding tokens ('{tokenizer.pad_token}').")
            else:
                print("Result: FAILURE! The model generated non-padding tokens after the EOS token.")
                # Decode the trailing tokens to see what they are
                trailing_text = tokenizer.decode(tokens_after_eos, skip_special_tokens=False)
                print("\n--- Decoded Trailing Tokens (Garbage) ---")
                print(trailing_text)
        else:
            print("Result: No tokens were generated after the EOS token.")

    else:
        print("Result: FAILURE! The model did not generate any End-of-Sequence tokens within the first 100 tokens.")
        full_generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        print("\n--- Full Generated Text (No EOS) ---")
        print(full_generated_text)

if __name__ == "__main__":
    check_padding()
