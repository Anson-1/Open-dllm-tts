"""
expand existing tokenizer with special tokens and audio tokens.
"""

import argparse
from pathlib import Path
from transformers import AutoTokenizer


def extend_tokenizer(
    base_tokenizer_path: Path,
    save_path: Path,
    num_global_tokens: int,
    num_semantic_tokens: int,
):
    """
    Extends a base tokenizer with additional special and audio-related tokens for TTS,
    and saves the new tokenizer to the specified path.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_tokenizer_path)

    print(f"Original vocab size: {len(tokenizer)}")

    # Define all the special tokens required for the TTS task
    global_tokens = [f"<|bicodec_global_{i}|>" for i in range(num_global_tokens)]
    semantic_tokens = [f"<|bicodec_semantic_{i}|>" for i in range(num_semantic_tokens)]
    pitch_value_tokens = [f"<|pitch_value_{i}|>" for i in range(1001)] + [
        f"<|pitch_var_value_{i}|>" for i in range(11)
    ]
    loudness_value_tokens = [f"<|loudness_value_{i}|>" for i in range(31)]
    speed_value_tokens = [f"<|speed_value_{i}|>" for i in range(11)]

    pitch_label_tokens = [f"<|pitch_label_{i}|>" for i in range(5)] + [
        f"<|pitch_var_label_{i}|>" for i in range(5)
    ]
    loudness_label_tokens = [f"<|loudness_label_{i}|>" for i in range(5)]
    speed_label_tokens = [f"<|speed_label_{i}|>" for i in range(5)]

    emotion_tokens = [f"<|emotion_{i}|>" for i in range(101)]
    age_tokens = [f"<|age_{i}|>" for i in range(5)]
    gender_tokens = [f"<|gender_{i}|>" for i in range(3)]

    special_tokens = [
        "<|task_vc|>",
        "<|task_tts|>",
        "<|task_asr|>",
        "<|task_s2s|>",
        "<|task_t2s|>",
        "<|task_cap|>",
        "<|task_understand|>",
        "<|task_controllable_tts|>",
        "<|task_prompt_tts|>",
        "<|task_edit|>",
        "<|start_content|>",
        "<|start_style_label|>",
        "<|start_style_prompt|>",
        "<|start_acoustic_token|>",
        "<|start_global_token|>",
        "<|start_semantic_token|>",
        "<|end_content|>",
        "<|end_style_label|>",
        "<|end_style_prompt|>",
        "<|end_acoustic_token|>",
        "<|end_global_token|>",
        "<|end_semantic_token|>",
    ]

    # Combine all new tokens
    additional_tokens = (
        global_tokens
        + semantic_tokens
        + pitch_value_tokens
        + pitch_label_tokens
        + speed_value_tokens
        + speed_label_tokens
        + loudness_value_tokens
        + loudness_label_tokens
        + age_tokens
        + gender_tokens
        + emotion_tokens
        + special_tokens
    )

    # Add new tokens to the tokenizer
    num_added_tokens = tokenizer.add_tokens(additional_tokens)
    print(f"Added {num_added_tokens} tokens to the tokenizer.")

    # Save the expanded tokenizer
    print(f"Saving expanded tokenizer to: {save_path}")
    save_path.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(save_path)

    print(f"New vocab size: {len(tokenizer)}")
    return tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extend a Hugging Face tokenizer with custom tokens for TTS and save it."
    )

    parser.add_argument(
        "--base_tokenizer_path",
        type=Path,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Path or Hugging Face model name of the base tokenizer.",
    )

    parser.add_argument(
        "--save_path",
        type=Path,
        default="tokenizers/qwen2.5-0.5b-instruct-tts",
        help="Path where the expanded tokenizer will be saved.",
    )

    parser.add_argument(
        "--num_global_tokens",
        type=int,
        default=4096,
        help="Number of global tokens."
    )

    parser.add_argument(
        "--num_semantic_tokens",
        type=int,
        default=8192,
        help="Number of semantic tokens.",
    )

    args = parser.parse_args()

    extend_tokenizer(
        args.base_tokenizer_path,
        args.save_path,
        args.num_global_tokens,
        args.num_semantic_tokens,
    )

    print("\n--- Verification ---")
    print(f"Loading tokenizer from {args.save_path} to verify.")
    tokenizer = AutoTokenizer.from_pretrained(args.save_path)

    test_token = "<|bicodec_semantic_8191|>"
    encoded = tokenizer.encode(test_token, add_special_tokens=False)
    decoded = tokenizer.decode(encoded)

    print(f"Test token: {test_token}")
    print(f"Encoded ID: {encoded}")
    print(f"Decoded token: {decoded}")
    assert decoded == test_token
    print("Verification successful!")
