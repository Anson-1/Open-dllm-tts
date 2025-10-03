"""
Orgainze text and audio tokens to a clean training format for Open-dLLM,
with separate input and label fields for both standard and controllable TTS.

This script generates .jsonl files where each line is a JSON object
containing "index", "input", and "label" keys.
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

# --- Integrated SparkVox Code ---

# (Constants and AttributeParser classes remain the same as before)
MEL_BOUNDARY_MALE = {"very_low": 144.275, "low": 163.172, "high": 211.044, "very_high": 249.549}
MEL_BOUNDARY_FEMALE = {"very_low": 224.325, "low": 257.532, "high": 313.213, "very_high": 352.569}
PITCHVAR_BOUNDARY_MALE = {"very_low": 0.101, "low": 0.142, "high": 0.207, "very_high": 0.222}
PITCHVAR_BOUNDARY_FEMALE = {"very_low": 0.107, "low": 0.144, "high": 0.204, "very_high": 0.219}
SPEED_BOUNDARY_ZH = {"very_low": 2.677, "low": 3.54, "high": 5.166, "very_high": 6.072}
SPEED_BOUNDARY_EN = {"very_low": 2.553, "low": 3.306, "high": 4.72, "very_high": 5.464}
LOUDNESS_BOUNDARY = {"very_low": -22.119, "low": -20.101, "high": -15.989, "very_high": -14.073}

TASK_TOKEN_MAP = {
    "vc": "<|task_vc|>",
    "tts": "<|task_tts|>",
    "asr": "<|task_asr|>",
    "s2s": "<|task_s2s|>",
    "t2s": "<|task_t2s|>",
    "understand": "<|task_understand|>",
    "caption": "<|task_cap|>",
    "controllable_tts": "<|task_controllable_tts|>",
    "prompt_tts": "<|task_prompt_tts|>",
    "speech_edit": "<|task_edit|>",
}

LEVELS_MAP = {
    "very_low": 0, "low": 1, "moderate": 2, "high": 3, "very_high": 4,
}

GENDER_MAP = {"female": 0, "male": 1}
AGE_MAP = {"Child": 0, "Teenager": 1, "Youth-Adult": 2, "Middle-aged": 3, "Elderly": 4}
EMO_MAP = {
    'UNKNOWN': 0, 'NEUTRAL': 1, 'ANGRY': 2, 'HAPPY': 3, 'SAD': 4, 'FEARFUL': 5, 'DISGUSTED': 6, 'SURPRISED': 7, 'SARCASTIC': 8, 'EXCITED': 9, 'SLEEPY': 10, 'CONFUSED': 11, 'EMPHASIS': 12, 'LAUGHING': 13, 'SINGING': 14, 'WORRIED': 15, 'WHISPER': 16, 'ANXIOUS': 17, 'NO-AGREEMENT': 18, 'APOLOGETIC': 19, 'CONCERNED': 20, 'ENUNCIATED': 21, 'ASSERTIVE': 22, 'ENCOURAGING': 23, 'CONTEMPT': 24,
}

GENDER_LABEL_MAP = {"f": "female", "m": "male", "female": "female", "male": "male"}
AGE_LABEL_MAP = {"child": "Child", "teenager": "Teenager", "youth-adult": "Youth-Adult", "middle-aged": "Middle-aged", "elderly": "Elderly"}

def age_group(age: int) -> str:
    if age < 12: return "Child"
    elif 12 <= age < 18: return "Teenager"
    elif 18 <= age < 40: return "Youth-Adult"
    elif 40 <= age < 60: return "Middle-aged"
    else: return "Elderly"

def hertz_to_mel(pitch: float) -> float:
    return 2595 * np.log10(1 + pitch / 700)

def mel_scale_group_male(mel: float) -> str:
    mel = max(0, mel)
    mel = min(1000, mel)
    if mel < MEL_BOUNDARY_MALE['very_low']: label = 'very_low'
    elif mel < MEL_BOUNDARY_MALE['low']: label = 'low'
    elif mel > MEL_BOUNDARY_MALE['very_high']: label = 'very_high'
    elif mel > MEL_BOUNDARY_MALE['high']: label = 'high'
    else: label = 'moderate'
    return label, int(mel)

def mel_scale_group_female(mel: float) -> str:
    mel = max(0, mel)
    mel = min(1000, mel)
    if mel < MEL_BOUNDARY_FEMALE['very_low']: label = 'very_low'
    elif mel < MEL_BOUNDARY_FEMALE['low']: label = 'low'
    elif mel > MEL_BOUNDARY_FEMALE['very_high']: label = 'very_high'
    elif mel > MEL_BOUNDARY_FEMALE['high']: label = 'high'
    else: label = 'moderate'
    return label, int(mel)

def pitch_std_group_male(pitch_std: float) -> str:
    pitch_std = max(0, pitch_std)
    pitch_std = min(0.5, pitch_std)
    if pitch_std < PITCHVAR_BOUNDARY_MALE['very_low']: label = 'very_low'
    elif pitch_std < PITCHVAR_BOUNDARY_MALE['low']: label = 'low'
    elif pitch_std > PITCHVAR_BOUNDARY_MALE['very_high']: label = 'very_high'
    elif pitch_std > PITCHVAR_BOUNDARY_MALE['high']: label = 'high'
    else: label = 'moderate'
    return label, int(round(pitch_std * 20))

def pitch_std_group_female(pitch_std: float) -> str:
    pitch_std = max(0, pitch_std)
    pitch_std = min(0.5, pitch_std)
    if pitch_std < PITCHVAR_BOUNDARY_FEMALE['very_low']: label = 'very_low'
    elif pitch_std < PITCHVAR_BOUNDARY_FEMALE['low']: label = 'low'
    elif pitch_std > PITCHVAR_BOUNDARY_FEMALE['very_high']: label = 'very_high'
    elif pitch_std > PITCHVAR_BOUNDARY_FEMALE['high']: label = 'high'
    else: label = 'moderate'
    return label, int(round(pitch_std * 20))

def speed_group_zh(speed: float) -> str:
    speed = max(0, speed)
    speed = min(10, speed)
    if speed < SPEED_BOUNDARY_ZH['very_low']: label = 'very_low'
    elif speed < SPEED_BOUNDARY_ZH['low']: label = 'low'
    elif speed > SPEED_BOUNDARY_ZH['very_high']: label = 'very_high'
    elif speed > SPEED_BOUNDARY_ZH['high']: label = 'high'
    else: label = 'moderate'
    return label, int(speed)

def speed_group_en(speed: float) -> str:
    speed = max(0, speed)
    speed = min(10, speed)
    if speed < SPEED_BOUNDARY_EN['very_low']: label = 'very_low'
    elif speed < SPEED_BOUNDARY_EN['low']: label = 'low'
    elif speed > SPEED_BOUNDARY_EN['very_high']: label = 'very_high'
    elif speed > SPEED_BOUNDARY_EN['high']: label = 'high'
    else: label = 'moderate'
    return label, int(speed)

def loudness_group(loudness: float) -> Tuple[str, int]:
    loudness = max(-30, loudness)
    loudness = min(-1, loudness)
    if loudness < LOUDNESS_BOUNDARY['very_low']: label = 'very_low'
    elif loudness < LOUDNESS_BOUNDARY['low']: label = 'low'
    elif loudness > LOUDNESS_BOUNDARY['very_high']: label = 'very_high'
    elif loudness > LOUDNESS_BOUNDARY['high']: label = 'high'
    else: label = 'moderate'
    loudness += 30
    return label, int(loudness)

class AttributeParser:
    @staticmethod
    def gender(gender: str) -> str:
        gender = gender.lower().replace(" ", "")
        return GENDER_LABEL_MAP[gender]
    @staticmethod
    def age(age: Union[str, int]) -> str:
        if isinstance(age, str): return AGE_LABEL_MAP[age]
        return age_group(age)
    @staticmethod
    def pitch_token(pitch: float, gender: str) -> Tuple[str, int]:
        assert gender in ['male', 'female'], gender
        mel = hertz_to_mel(pitch)
        if gender == 'male': label, value = mel_scale_group_male(mel)
        else: label, value = mel_scale_group_female(mel)
        return label, value
    @staticmethod
    def pitch_std_token(pitch: float, gender: str) -> Tuple[str, float]:
        assert gender in ['male', 'female']
        if gender == 'male': label, value = pitch_std_group_male(pitch)
        else: label, value = pitch_std_group_female(pitch)
        return label, value
    @staticmethod
    def speed_token(speed: float, lang: str) -> Tuple[str, float]:
        assert lang in ['zh', 'en']
        if lang == 'zh': label, value = speed_group_zh(speed)
        else: label, value = speed_group_en(speed)
        return label, value
    @staticmethod
    def loudness_token(loudness: float) -> Tuple[str, float]:
        label, value = loudness_group(loudness)
        return label, value

# --- Main Data Processing Logic ---

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Reads a .jsonl file and returns a list of dictionaries."""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def is_chinese(text):
    return bool(re.findall(r'[\u4e00-\u9fff]', text))

def update_metadata(metadata: list) -> list:
    new_metadata = []
    for meta in tqdm(metadata, desc="Updating metadata"):
        text = meta.get('text', '')
        if 'syllable_num' not in meta or 'speech_duration' not in meta or meta['speech_duration'] == 0:
            continue
        speed = meta['syllable_num'] / meta['speech_duration']
        if speed > 10: continue
        lang = 'zh' if is_chinese(text) else 'en'
        
        if 'pitch' not in meta or 'gender' not in meta or 'pitch_std' not in meta or 'age' not in meta or 'emotion' not in meta:
            continue

        speed_label, speed_value = AttributeParser.speed_token(speed, lang=lang)
        mel_label, mel_value = AttributeParser.pitch_token(meta['pitch'], meta['gender'])
        pitch_std_label, pitch_std_value = AttributeParser.pitch_std_token(meta['pitch_std'], meta['gender'])

        age_id = AGE_MAP[meta['age']]
        gender_id = GENDER_MAP[meta['gender']]
        emotion_upper = meta['emotion'].upper()
        emotion_id = EMO_MAP.get(emotion_upper, EMO_MAP['UNKNOWN']) # Default to UNKNOWN

        pitch_level_id = LEVELS_MAP[mel_label]
        pitch_std_level_id = LEVELS_MAP[pitch_std_label]
        speed_level_id = LEVELS_MAP[speed_label]

        attribte_ids = [age_id, gender_id, emotion_id, pitch_level_id, pitch_std_level_id, speed_level_id]
        acoustic_ids = [mel_value, pitch_std_value, speed_value]

        new_meta = {
            'index': meta['index'],
            'language': lang,
            'text': text,
            'attribte_ids': attribte_ids,
            'acoustic_ids': acoustic_ids,
        }
        new_metadata.append(new_meta)

    return new_metadata

def process(meta: Dict[str, Any], code_dir: Path, gt_num: int) -> Dict[str, Any]:
    try:
        tokens = torch.load(f'{code_dir}/{meta["index"]}.pt', weights_only=True)
    except FileNotFoundError:
        return None
    except Exception as e:
        # Catch other torch.load errors like corrupted files
        # print(f'Warning: Skipping {meta["index"]} due to error: {e}')
        return None

    if len(tokens) <= gt_num:
        return None # Skip files that don't have semantic tokens

    global_tokens, semantic_tokens = tokens[:gt_num], tokens[gt_num:]
    global_tokens_str = "".join([f"<|bicodec_global_{i}|>" for i in global_tokens])
    semantic_tokens_str = "".join([f"<|bicodec_semantic_{i}|>" for i in semantic_tokens])

    # --- Standard TTS ---
    tts_input = "".join([
        TASK_TOKEN_MAP["tts"],
        "<|start_content|>",
        meta["text"],
        "<|end_content|>",
        "<|start_global_token|>",
        global_tokens_str,
        "<|end_global_token|>",
    ])
    tts_label = "".join(["<|start_semantic_token|>", semantic_tokens_str, "<|im_end|>"])

    # --- Controllable TTS ---
    attribte_tokens = []
    for tag, id in zip(["age", "gender", "emotion", "pitch_label", "pitch_var_label", "speed_label"], meta["attribte_ids"]):
        attribte_tokens.append(f"<|{tag}_{id}|>")

    gender_token, pitch_token, speed_token = attribte_tokens[1], attribte_tokens[3], attribte_tokens[5]
    attribte_tokens_str = "".join([gender_token, pitch_token, speed_token])

    acoustic_tokens = []
    for tag, id in zip(["pitch_value", "pitch_var_value", "speed_value"], meta["acoustic_ids"]):
        acoustic_tokens.append(f"<|{tag}_{id}|>")

    pitch_value_token, speed_value_token = acoustic_tokens[0], acoustic_tokens[2]
    acoustic_tokens_str = "".join([pitch_value_token, speed_value_token])

    control_tts_input = "".join([
        TASK_TOKEN_MAP["controllable_tts"],
        "<|start_content|>",
        meta["text"],
        "<|end_content|>",
        "<|start_style_label|>",
        attribte_tokens_str,
        "<|end_style_label|>",
    ])
    control_tts_label = "".join([
        "<|start_acoustic_token|>",
        acoustic_tokens_str,
        "<|end_acoustic_token|>",
        "<|start_global_token|>",
        global_tokens_str,
        "<|end_global_token|>",
        "<|start_semantic_token|>",
        semantic_tokens_str,
        "<|im_end|>",
    ])

    return {
        "index": meta["index"],
        "tts_input": tts_input,
        "tts_label": tts_label,
        "control_tts_input": control_tts_input,
        "control_tts_label": control_tts_label,
    }

def process_data_multithread(metadata, code_dir, gt_num, max_workers=128):
    processed_data = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process, meta, code_dir, gt_num) for meta in metadata]
        for future in tqdm(as_completed(futures), total=len(futures)):
            outputs = future.result()
            if outputs is not None:
                processed_data.append(outputs)
    return processed_data

def main():
    # --- Hardcoded paths ---
    jsonl_file = Path("/data/anson/Open-dLLM/m3ed.jsonl")
    save_dir = Path("/data/anson/Open-dLLM/data/tts_dataset_with_labels")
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
        print(f"Found test set file at: {test_file_path}")
        with open(test_file_path, 'r') as f:
            test_indexes = {line.strip() for line in f}
    else:
        print(f"Warning: Test set file not found at {test_file_path}. No validation set will be created.")
    
    train_indexes = all_indexes - test_indexes

    metadata = update_metadata(metadata)

    processed_data = process_data_multithread(metadata, code_dir, gt_num)

    # Separate data into splits
    splits = defaultdict(list)
    for item in processed_data:
        index = item['index']
        is_test = index in test_indexes
        
        # Add to standard TTS split
        splits["val_tts" if is_test else "train_tts"].append({
            "index": item["index"],
            "input": item["tts_input"],
            "label": item["tts_label"],
        })
        
        # Add to controllable TTS split
        splits["val_control_tts" if is_test else "train_control_tts"].append({
            "index": item["index"],
            "input": item["control_tts_input"],
            "label": item["control_tts_label"],
        })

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
