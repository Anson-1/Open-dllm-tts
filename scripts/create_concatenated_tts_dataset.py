"""
Orgainze text and audio tokens to a simplified, single-sequence training format.

This script generates .jsonl files where each line is a JSON object
containing a single "text" key, which holds the concatenated input and label sequence.
"""

import re
import os
import torch
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Tuple, Union
from collections import defaultdict

# --- Integrated SparkVox Code (abridged for brevity) ---

TASK_TOKEN_MAP = {
    "tts": "<|task_tts|>",
}

# --- Main Data Processing Logic ---

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Reads a .jsonl file and returns a list of dictionaries."""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def process_sample(meta: Dict[str, Any], code_dir: Path, gt_num: int) -> Dict[str, Any]:
    """Processes a single metadata entry to create a concatenated text sequence."""
    try:
        # Set weights_only=True for security, as recommended by the warning.
        tokens = torch.load(f'{code_dir}/{meta["index"]}.pt', weights_only=True)
    except Exception:
        return None

    # Skip if there are no semantic tokens to predict
    if len(tokens) <= gt_num:
        return None

    global_tokens, semantic_tokens = tokens[:gt_num], tokens[gt_num:]
    global_tokens_str = "".join([f"<|bicodec_global_{i}|>" for i in global_tokens])
    semantic_tokens_str = "".join([f"<|bicodec_semantic_{i}|>" for i in semantic_tokens])

    # --- Standard TTS Sequence --- 
    # Concatenate all parts into a single string.
    full_text = "".join([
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
        "text": full_text,
    }

def process_data_multithread(metadata, code_dir, gt_num, max_workers=128):
    processed_data = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_sample, meta, code_dir, gt_num) for meta in metadata]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing samples"):
            outputs = future.result()
            if outputs is not None:
                processed_data.append(outputs)
    return processed_data

def main():
    # --- Hardcoded paths ---
    jsonl_file = Path("/data/anson/Open-dLLM/m3ed.jsonl")
    save_dir = Path("/data/anson/Open-dLLM/data/tts_dataset_simple")
    code_dir = Path("/mnt/lsk_nas/anson/Spark/SparkVox/local/m3ed")
    gt_num = 64
    # -----------------------

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    metadata = read_jsonl(jsonl_file)
    all_indexes = {meta["index"] for meta in metadata}
    
    test_indexes = set()
    test_file_path = jsonl_file.parent / "test.txt"
    if test_file_path.exists():
        print(f"Found test set file: {test_file_path}")
        with open(test_file_path, 'r') as f:
            test_indexes = {line.strip() for line in f}
    else:
        print(f"Warning: Test set file not found at {test_file_path}. No validation set will be created.")
    
    # The `update_metadata` step is not needed for this simplified format.

    processed_data = process_data_multithread(metadata, code_dir, gt_num)

    # Separate data into train and val splits
    splits = defaultdict(list)
    for item in processed_data:
        split_name = "val" if item['index'] in test_indexes else "train"
        # Append a dictionary with only the "text" key to match the desired format
        splits[split_name].append({"text": item["text"]})

    # Save each split as a .jsonl file
    print(f"Saving dataset as .jsonl files to {save_dir}")
    for split_name, data_list in splits.items():
        if not data_list:
            continue
        output_file = save_dir / f"{split_name}.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in data_list:
                f.write(json.dumps(item) + '\n')
        print(f"Saved {len(data_list)} samples to {output_file}")

    print("Dataset saved successfully.")

if __name__ == "__main__":
    main()
