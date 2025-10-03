import yaml
import json
import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm

# --- Configuration ---
CONFIG_PATH = "configs/pretrain/qwen2_instruct_tts_final.yaml"
# The user specified the actual data file.
DATA_FILE_PATH = "/data/anson/Open-dLLM/data/tts_dataset_simple/train.jsonl"

def analyze():
    """
    Analyzes the sequence lengths of a JSONL dataset after tokenization.
    """
    print("--- Starting Data Length Analysis ---")

    # --- Load configuration to get tokenizer path and text key ---
    print(f"--- Loading configuration from {CONFIG_PATH} ---")
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)
    
    data_config = config['data']
    model_config = config['model']
    text_keys = data_config['text_keys']
    tokenizer_path = model_config['tokenizer_path']
    print(f"Text key: '{text_keys}'")
    print(f"Tokenizer path: {tokenizer_path}\n")

    # --- Initialize Tokenizer ---
    print("--- Initializing tokenizer ---")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    print("Tokenizer loaded.\n")

    # --- Process the data file line by line ---
    print(f"--- Analyzing data from {DATA_FILE_PATH} ---")
    sequence_lengths = []
    
    # First, count the number of lines for the progress bar
    try:
        with open(DATA_FILE_PATH, 'r') as f:
            num_lines = sum(1 for line in f)
    except FileNotFoundError:
        print(f"!!! ERROR: Data file not found at {DATA_FILE_PATH} !!!")
        return

    with open(DATA_FILE_PATH, 'r') as f:
        for line in tqdm(f, total=num_lines, desc="Processing lines"):
            try:
                data = json.loads(line)
                text = data.get(text_keys)
                if text:
                    # Tokenize the text to get the length
                    tokens = tokenizer.encode(text, add_special_tokens=False)
                    sequence_lengths.append(len(tokens))
            except json.JSONDecodeError:
                print(f"Warning: Could not decode JSON from line: {line.strip()}")

    if not sequence_lengths:
        print("!!! No data was processed. Please check the file path and text key. !!!")
        return

    # --- Calculate and Print Statistics ---
    lengths_np = np.array(sequence_lengths)
    
    print("\n--- Analysis Complete ---")
    print(f"Processed {len(lengths_np)} sequences.\n")
    print("--- Sequence Length Statistics ---")
    print(f"Min length:    {np.min(lengths_np)}")
    print(f"Mean length:   {np.mean(lengths_np):.2f}")
    print(f"Median length: {np.median(lengths_np)}")
    print(f"Max length:    {np.max(lengths_np)}\n")
    
    print("--- Percentiles ---")
    print(f"90th percentile: {np.percentile(lengths_np, 90)}")
    print(f"95th percentile: {np.percentile(lengths_np, 95)}")
    print(f"99th percentile: {np.percentile(lengths_np, 99)}")
    print(f"99.9th percentile: {np.percentile(lengths_np, 99.9)}\n")

    print("--- Recommendation ---")
    p99 = int(np.percentile(lengths_np, 99))
    # Round up to a multiple of 8 for efficiency
    p99_rounded = (p99 + 7) & -8
    print(f"A `max_seq_len` of {p99_rounded} would cover 99% of your data and is optimized for hardware efficiency.")
    print("If you have enough GPU memory, you could set it to the overall max length, but using a 99th percentile is often a good balance.")


if __name__ == "__main__":
    analyze()
