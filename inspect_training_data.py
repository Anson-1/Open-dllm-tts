import yaml
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from veomni.data.data_transform import process_pretrain_example
from functools import partial

# --- Configuration ---
CONFIG_PATH = "configs/pretrain/qwen2_instruct_tts_final.yaml"
NUM_EXAMPLES_TO_CHECK = 3

def inspect_data():
    """
    This script loads the training configuration, processes a few examples,
    and then manually applies the LLaDADataCollator to demonstrate the
    final batch structure used for training.
    """
    print(f"--- Loading configuration from {CONFIG_PATH} ---")
    with open(CONFIG_PATH, 'r') as f:
        config = yaml.safe_load(f)

    data_config = config['data']
    model_config = config['model']

    train_path = data_config['train_path']
    max_seq_len = data_config['max_seq_len']
    text_keys = data_config['text_keys']
    tokenizer_path = model_config['tokenizer_path']

    print(f"Train path: {train_path}")
    print(f"Max seq len: {max_seq_len}")
    print(f"Tokenizer path: {tokenizer_path}\n")

    # --- Initialize Tokenizer and Collator ---
    print("--- Initializing tokenizer and collator ---")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    print(f"Tokenizer loaded. EOS token: '{tokenizer.eos_token}', ID: {tokenizer.eos_token_id}")

    from veomni.data.llada_collator import LLaDADataCollator
    llada_collator = LLaDADataCollator(eos_token_id=tokenizer.eos_token_id)
    print("LLaDA Collator Initialized.\n")

    # --- Load Data Sample ---
    print(f"--- Loading {NUM_EXAMPLES_TO_CHECK} examples from {train_path} ---")
    dataset = pq.ParquetDataset(train_path)
    table = dataset.fragments[0].to_table(columns=[text_keys])
    examples = table.to_pylist()[:NUM_EXAMPLES_TO_CHECK]
    print(f"Loaded {len(examples)} examples.\n")

    # --- Create the data transform function ---
    transform = partial(
        process_pretrain_example,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        text_keys=text_keys,
    )

    # --- Process individual examples ---
    processed_list = []
    for example in examples:
        processed_examples = transform(example)
        if processed_examples:
            processed_list.append(processed_examples[0])
    
    print(f"--- {len(processed_list)} individual examples processed. Now applying collator... ---\n")

    # --- Manually apply the collator to the list of processed examples ---
    batch = llada_collator(processed_list)

    print("--- Inspected Collated Batch ---")
    input_ids = batch['input_ids']
    labels = batch['labels']
    attention_mask = batch['attention_mask']

    print(f"Shape of batched input_ids: {input_ids.shape}")
    print(f"Shape of batched labels: {labels.shape}")
    print(f"Shape of batched attention_mask: {attention_mask.shape}\n")

    # --- Decode and inspect each item in the batch ---
    for i in range(input_ids.shape[0]):
        print(f"--- Batch Item #{i+1} ---")
        
        item_input_ids = input_ids[i]
        item_labels = labels[i]

        print(f"Length of sequence: {len(item_input_ids)}")

        # Check the padding
        num_eos_tokens = (item_input_ids == tokenizer.eos_token_id).sum().item()
        print(f"Number of EOS tokens found: {num_eos_tokens}")

        print("\nDecoded input_ids:")
        print(tokenizer.decode(item_input_ids))

        print("\nDecoded labels (should be identical to input_ids):")
        print(tokenizer.decode(item_labels))
        print("-" * 20 + "\n")

if __name__ == "__main__":
    inspect_data()
