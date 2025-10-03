"""
Orgainze text and audio tokens to a single sequence for Open-dLLM training.
This script creates a simplified dataset format, similar to what's used for coder models,
by concatenating text, global audio tokens, and semantic audio tokens into a single
text field in the output .jsonl file.
"""

import re
import os
import torch
import json
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List
from collections import defaultdict

# --- Constants ---

TASK_TOKEN_MAP = {
    "tts": "<|task_tts|>",
}

# --- Main Data Processing Logic ---

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Reads a .jsonl file and returns a list of dictionaries."""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def process_sample(meta: Dict[str, Any], code_dir: Path, gt_num: int) -> Dict[str, Any]:
    """
    Processes a single metadata entry to create a concatenated text sequence.
    """
    try:
        # Load the global and semantic tokens from the .pt file
        tokens = torch.load(f'{code_dir}/{meta["index"]}.pt')
    except FileNotFoundError:
        # This sample will be skipped if the .pt file doesn't exist
        return None

    global_tokens, semantic_tokens = tokens[:gt_num], tokens[gt_num:]

    # Skip samples that don't have semantic tokens to predict
    if len(semantic_tokens) == 0:
        return None

    # Convert token IDs to their string representation (e.g., "<|bicodec_global_123|>")
    global_tokens_str = "".join([f"<|bicodec_global_{i}|>" for i in global_tokens])
    semantic_tokens_str = "".join([f"<|bicodec_semantic_{i}|>" for i in semantic_tokens])

    # Assemble the final sequence. The model will learn to predict the semantic tokens
    # based on the preceding text and global tokens.
    full_text_sequence = "".join([
        TASK_TOKEN_MAP["tts"],
        "<|start_content|>",
        meta["text"],
        "<|end_content|>",
        "<|start_global_token|>",
        global_tokens_str,
        "<|end_global_token|>",
        "<|start_semantic_token|>",
        semantic_tokens_str,
        "<|im_end|>",
    ])

    return {
        "index": meta["index"],
        "text": full_text_sequence,
    }

def process_data_multithread(metadata, code_dir, gt_num, max_workers=128):
    """Processes all metadata entries in parallel."""
    processed_data = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_sample, meta, code_dir, gt_num) for meta in metadata]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing samples"):
            result = future.result()
            if result is not None:
                processed_data.append(result)
    return processed_data

def main():
    # --- Configuration ---
    # Define the paths for input data and where to save the output dataset.
    jsonl_file = Path("/data/anson/Open-dLLM/m3ed.jsonl")
    save_dir = Path("./data/tts_dataset_simple_jsonl")
    code_dir = Path("/mnt/lsk_nas/anson/Spark/SparkVox/local/m3ed")
    gt_num = 4096 # Number of global tokens

    # --- Script ---
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
        print(f"Created output directory: {save_dir}")

    print(f"Reading metadata from {jsonl_file}...")
    metadata = read_jsonl(jsonl_file)
    
    # Identify test samples to create a validation set
    test_indexes = {meta["index"] for meta in metadata if meta.get("split") == "test"}
    
    # The original script had an `update_metadata` step. Since the simplified format
    # doesn't use those attributes, we can skip it to speed up processing.

    processed_data = process_data_multithread(metadata, code_dir, gt_num)

    # --- DEBUG: Report how many samples were successfully processed ---
    print(f"Successfully processed {len(processed_data)} out of {len(metadata)} total samples.")

    # Separate data into 'train' and 'val' splits
    splits = defaultdict(list)
    for item in processed_data:
        split_name = "val" if item['index'] in test_indexes else "train"
        splits[split_name].append({"text": item["text"]})

    # Save each split as a .jsonl file
    print(f"Saving dataset as .jsonl files to {save_dir}")
    if not splits:
        # --- DEBUG: Report if there's nothing to save ---
        print("No data to save after filtering and splitting. No files will be written.")
    else:
        for split_name, data_list in splits.items():
            if not data_list:
                print(f"No data for split '{split_name}', skipping.")
                continue
            
            output_file = save_dir / f"{split_name}.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for item in data_list:
                    f.write(json.dumps(item) + '\n')
            # --- DEBUG: Report file saving ---
            print(f"Saved {len(data_list)} samples to {output_file}")

    print("Dataset preparation complete.")

if __name__ == "__main__":
    main()

