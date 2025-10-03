import pandas as pd

def inspect_parquet_full_text(file_path, num_rows=3):
    """Reads a Parquet file and prints the full text of the first few rows."""
    try:
        print(f"--- Reading file: {file_path} ---")
        df = pd.read_parquet(file_path)

        print(f"\n--- Showing full 'text' content for the first {num_rows} rows ---\n")

        for i in range(min(num_rows, len(df))):
            print(f"==================== ROW {i} ====================")
            text_content = df.iloc[i]['text']
            print(text_content)
            print("==============================================\n")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    file_to_inspect = "/data/anson/Open-dLLM/data/tts_dataset_simple_parquet/train.parquet"
    inspect_parquet_full_text(file_to_inspect)