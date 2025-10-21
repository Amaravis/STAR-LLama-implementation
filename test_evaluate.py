from dataclasses import dataclass
import wandb
from typing import List, Optional, Tuple, Union
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import default_data_collator
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from contextlib import nullcontext
from datetime import datetime
from llama_recipes.utils.memory_utils import MemoryTrace
import time
import os
import contextlib
import json
from transformers.data import DataCollatorForSeq2Seq
from tqdm import tqdm
import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import copy
from torch.utils.data import Dataset
from tqdm import tqdm
from datasets import load_from_disk
import random
import numpy as np
from omegaconf import OmegaConf


def extract_reasoning_text(response):
    reasoning_text = []
    output_prediction = ""
    for line in response.splitlines():
        if "####" in line:
            parts = line.split("####", 1)
            reasoning_text.append(parts[0].strip())
            output_prediction = parts[1].strip()
            break
        else:
            reasoning_text.append(line)
    reasoning_text = "\n".join(reasoning_text)
    return reasoning_text, output_prediction

def _extract_target_from_answer(answer):
    target = ""
    for line in answer.splitlines():
        if "####" in line:
            target = line.split("####", 1)[-1].strip()
            break
    return target  # if target else answer.strip()

# --- New: per-example processing that computes accuracy ---
def tokenize_add_label_single(batch, few_shot_data, tokenizer, model, generation_config=None, device=None):

    if device is None:
        device = model.device

    # default generation settings (can be overridden by generation_config)
    gen_cfg = {
        "max_new_tokens": 512,
        "temperature": 0.1,
        "do_sample": True,
        "top_k": 50,
    }
    if generation_config:
        gen_cfg.update(generation_config)

    questions = [q + "\n" for q in batch["question"]]
    answers   = batch["answer"]
    n = len(questions)

    reasoning_texts = []
    predictions = []
    targets = []
    correct_flags = []
    incorrect_count = 0

    # ensure pad token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for i, q in enumerate(questions):

        convo = [few_shot_data[0], {"role": "user", "content": q}]
        prompt = tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True)


        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(device)


        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                pad_token_id=pad_id,
                use_cache=True,
                **gen_cfg
            )


        if isinstance(generated, dict) and "sequences" in generated:
            generated = generated["sequences"]


        input_len = inputs["input_ids"].shape[1]
        seq = generated[0, input_len:]
        txt = tokenizer.decode(seq, skip_special_tokens=True)


        reasoning, pred = extract_reasoning_text(txt)
        target = _extract_target_from_answer(answers[i])


        pred_norm = (pred or "").strip().lower()
        target_norm = (target or "").strip().lower()

        is_correct = (pred_norm == target_norm)
        if not is_correct:
            incorrect_count += 1
        print(q)
        print(reasoning)
        print(pred)
        print(target)


        reasoning_texts.append(reasoning)
        predictions.append(pred)
        targets.append(target)
        correct_flags.append(is_correct)

    accuracy = 1.0 - (incorrect_count / n) if n > 0 else 0.0

    return {
        "reasoning": reasoning_texts,
        "prediction": predictions,
        "target": targets,
        "correct": correct_flags,
        "accuracy": [accuracy] * n
    }


if __name__ == "__main__":
    #model_name = 'meta-llama/Llama-3.2-3B-Instruct'
    cfg = OmegaConf.load("test_evaluate.yaml")
    model_name = cfg.model.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    #model = AutoModelForCausalLM.from_pretrained(
    #model_name,
    #torch_dtype=torch.bfloat16,
    #device_map="cuda")
    #"/content/drive/MyDrive/content/test_model/epoch2"
    model = AutoModelForCausalLM.from_pretrained(
    cfg.model.model_path,
    device_map=cfg.runtime.device_map,
    torch_dtype=torch.bfloat16
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    with open("few_shot_examples.json", "r") as f:
        few_shot_data = json.load(f)

    test_dataset = datasets.load_dataset("openai/gsm8k", "main", split="test",num_proc=8)
    print("load done")

    result = tokenize_add_label_single(test_dataset, few_shot_data, tokenizer, model)
    print(result["accuracy"])