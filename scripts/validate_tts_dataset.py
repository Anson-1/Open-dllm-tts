"""
Validates the processed TTS dataset by loading a sample and applying the
final tokenization and label-masking logic.
"""

import torch
from datasets import DatasetDict
from transformers import AutoTokenizer

# --- Configuration ---
DATASET_PATH = "./data/tts_dataset_text"
TOKENIZER_PATH = "tokenizers/qwen2.5-0.5b-instruct-tts"
SPLIT_TO_CHECK = "train_control_tts" # The more complex split

def validate_dataset():
    """Loads, processes, and prints a sample for validation."""
    print(f"Loading dataset from: {DATASET_PATH}")
    try:
        dataset = DatasetDict.load_from_disk(DATASET_PATH)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}")
        print("Please make sure you have run the prepare_tts_data.py script successfully.")
        return

    print(f"Loading tokenizer from: {TOKENIZER_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

    print(f"\n--- Validating one sample from '{SPLIT_TO_CHECK}' split ---")
    
    # Take the first sample
    sample = dataset[SPLIT_TO_CHECK][0]
    full_text = sample['text']
    input_len = sample['input_len']

    # 1. Separate the input and label strings using the saved input_len
    # Note: This assumes character length, which is what we saved.
    input_text = full_text[:input_len]
    label_text = full_text[input_len:]

    print(f"\n[1] Original Full Text (truncated):\n{full_text[:200]}...\n")
    print(f"[2] Input Part:\n{input_text}\n")
    print(f"[3] Label Part (truncated):\n{label_text[:200]}...\n")

    # 2. Tokenize the full text string to get input_ids
    input_ids = tokenizer.encode(full_text, add_special_tokens=False)
    print(f"[4] Full tokenized input_ids (truncated):\n{input_ids[:20]}...\n")

    # 3. Tokenize the input part to find out how many tokens to mask
    input_ids_for_len_check = tokenizer.encode(input_text, add_special_tokens=False)
    num_input_tokens = len(input_ids_for_len_check)
    print(f"[5] Number of tokens in the Input Part: {num_input_tokens}\n")

    # 4. Create the labels tensor
    labels = list(input_ids) # Make a copy
    labels[:num_input_tokens] = [-100] * num_input_tokens
    print(f"[6] Final `labels` for loss calculation (truncated):\n{labels[:num_input_tokens+10]}...\n")

    # 5. Verification Step
    print("--- Verification ---")
    decoded_input_ids = tokenizer.decode(input_ids)
    # Filter out -100 and decode the label part
    decoded_labels = tokenizer.decode([token for token in labels if token != -100])
    
    print(f"Decoded full input_ids match original text: {decoded_input_ids == full_text}")
    print(f"Decoded labels match original label text: {decoded_labels == label_text}")

    if decoded_input_ids == full_text and decoded_labels == label_text:
        print("\n✅ Validation successful! The data format is correct.")
    else:
        print("\n❌ Validation failed. There is a mismatch in the data.")

if __name__ == "__main__":
    validate_dataset()
