"""
Inference script for conditional TTS, using hardcoded values from a training sample.
"""

import torch
from transformers import AutoTokenizer
import os

# Import the custom model and generation config classes
from veomni.models.transformers.qwen2.modeling_qwen2 import Qwen2ForCausalLM
from veomni.models.transformers.qwen2.generation_utils import MDMGenerationConfig

@torch.no_grad()
def main():
    # --- Hardcoded Configuration from Training Sample ---
    model_path = "/data/anson/Open-dLLM/logs/Qwen2.5-Instruct-0.5B-TTS-parquet/checkpoints/global_step_600/hf_ckpt"
    tokenizer_path = "/data/anson/Open-dLLM/tokenizers/qwen2.5-0.5b-instruct-tts"
    
    print("--- Loading Model and Tokenizer ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load LLM Tokenizer
    llm_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    if llm_tokenizer.mask_token is None:
        llm_tokenizer.add_special_tokens({'mask_token': '[MASK]'}) # Corrected escaping for single quote
    mask_token_id = llm_tokenizer.mask_token_id
    print("LLM Tokenizer loaded.")

    # 2. Load Model
    print(f"Loading model from: {model_path}")
    model = Qwen2ForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model.to(device).eval()
    print("Model loaded successfully.")

    # === Diffusion generation of semantic tokens ===
    print("\n--- Generating Semantic Tokens (Diffusion) ---")
    
    # Construct the prompt using the hardcoded text and global tokens
    prompt_text = (
        f"<|task_tts|><|start_content|>靠你这张脸买东西能打折。<|end_content|><|start_global_token|><|bicodec_global_3879|><|bicodec_global_3387|><|bicodec_global_1925|><|bicodec_global_3441|><|bicodec_global_6|><|bicodec_global_3841|><|bicodec_global_2375|><|bicodec_global_2122|><|bicodec_global_867|><|bicodec_global_2320|><|bicodec_global_2781|><|bicodec_global_4018|><|bicodec_global_841|><|bicodec_global_3860|><|bicodec_global_3315|><|bicodec_global_1634|><|bicodec_global_3915|><|bicodec_global_895|><|bicodec_global_3544|><|bicodec_global_3080|><|bicodec_global_2348|><|bicodec_global_2631|><|bicodec_global_2978|><|bicodec_global_1480|><|bicodec_global_3574|><|bicodec_global_3887|><|bicodec_global_4036|><|bicodec_global_1509|><|bicodec_global_748|><|bicodec_global_1997|><|bicodec_global_2023|><|bicodec_global_2125|><|end_global_token|>"
    )
    input_ids = llm_tokenizer.encode(prompt_text, return_tensors="pt").to(device)

    generation_config = MDMGenerationConfig(
        mask_token_id=mask_token_id,
        pad_token_id=llm_tokenizer.pad_token_id if llm_tokenizer.pad_token_id is not None else llm_tokenizer.eos_token_id,
        eos_token_id=llm_tokenizer.eos_token_id,
        max_new_tokens=514,
        steps=128,
        temperature=0.8,
        alg='p2',
        return_dict_in_generate=True,
    )

    outputs = model.diffusion_generate(
        inputs=input_ids,
        generation_config=generation_config
    )
    print("Generation complete.")

    prompt_len = input_ids.shape[1]
    generated_ids = outputs.sequences[0, prompt_len:]
    decoded_output = llm_tokenizer.decode(generated_ids, skip_special_tokens=False)

    print("\n--- Generated Semantic Tokens ---")
    print(decoded_output)
    print("\nNOTE: This is a sequence of discrete audio tokens, not a playable audio file.")

if __name__ == "__main__":
    main()