"""
Inspects a Hugging Face dataset saved in Arrow format.

This script loads a dataset from a specified directory,
prints its schema, the total number of samples, and the first few examples.
"""

import argparse
from datasets import load_from_disk

def inspect_dataset(dataset_path: str, num_examples: int = 5):
    """
    Loads and inspects a dataset.

    Args:
        dataset_path (str): The path to the dataset directory.
        num_examples (int): The number of examples to print.
    """
    try:
        # Load the dataset from the specified path
        dataset = load_from_disk(dataset_path)
    except FileNotFoundError:
        print(f"Error: Dataset not found at '{dataset_path}'")
        return

    print(f"Successfully loaded dataset from '{dataset_path}'")
    print("\n" + "="*50)
    
    # Print the schema
    print("Dataset Schema:")
    print(dataset.features)
    
    print("\n" + "="*50)
    
    # Print the number of rows
    print(f"Number of samples: {len(dataset)}")
    
    print("\n" + "="*50)

    # Print the first few examples
    print(f"First {num_examples} examples:")
    for i in range(min(len(dataset), num_examples)):
        print(f"--- Example {i+1} ---")
        print(dataset[i])
        print("\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a Hugging Face dataset.")
    parser.add_argument("dataset_path", type=str, help="The path to the dataset directory (e.g., '/path/to/dataset/train').")
    parser.add_argument("--num_examples", type=int, default=5, help="Number of examples to display.")
    
    args = parser.parse_args()
    
    inspect_dataset(args.dataset_path, args.num_examples)
