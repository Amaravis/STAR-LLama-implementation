import os
from datasets import load_dataset

# point HF to your cache directory (optional if HF_DATASETS_CACHE already set)
cache_dir = "/scratch/svaidy33/hf_cache"

if __name__ == "__main__":
    # Force a fresh download/rebuild to avoid partial/incomplete leftovers
    #dataset = datasets.load_dataset("openai/gsm8k", 'main', streaming=True, split="train")
    ds = load_dataset("openai/gsm8k", "main", split="train", download_mode="force_redownload", num_proc=8)
    print("Loaded dataset length:", len(ds))
    #print("Cache dir used:", cache_dir)