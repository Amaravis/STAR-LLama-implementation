import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import copy
from torch.utils.data import Dataset
from tqdm import tqdm
from multiprocess import set_start_method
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
    return target #if target else answer.strip()

def tokenize_add_label_batched(batch, few_shot_data, tokenizer, model):
    """
    Batched version for use with datasets.map(batched=True, num_proc=1).
    Expects global `tokenizer` and `model`. Runs GPU generation in batches.
    """
    questions = [q + "\n" for q in batch["question"]]
    answers   = batch["answer"]
    bsz = len(questions)

    # -------- 1) First-pass generation (batched) --------
    prompts = []
    for q in questions:
        convo = [*few_shot_data, {"role": "user", "content": q}]
        prompts.append(tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True))

    # ensure pad token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=True,
            pad_token_id=pad_id,
            top_k=50,
            use_cache=True
        )

    if isinstance(generated, dict) and "sequences" in generated:
        generated = generated["sequences"]  # HF newer return type

    #input_lens = inputs["attention_mask"].sum(dim=1).tolist()
    input_lens = inputs["input_ids"].shape[1]
    first_responses = []
    for i in range(bsz):
        # strip the prompt portion per item
        seq = generated[i, input_lens:]
        txt = tokenizer.decode(seq, skip_special_tokens=True)
        first_responses.append(txt)

    # parse predictions + gold targets
    reasoning_texts = [None] * bsz
    predictions     = [None] * bsz
    targets         = [_extract_target_from_answer(a) for a in answers]

    incorrect_idx = []
    for i, resp in enumerate(first_responses):
        r, pred = extract_reasoning_text(resp)
        reasoning_texts[i] = r
        predictions[i] = pred
        if (pred or "").strip().lower() != targets[i].strip().lower():
            incorrect_idx.append(i)

    # -------- 2) (Optional) second pass with hint, only for incorrect items --------
    if incorrect_idx:
        hint_prompts = []
        for i in incorrect_idx:
            q = questions[i]
            hint = targets[i]
            convo = [*few_shot_data, {"role": "user", "content": f"{q} Hint: {hint}"}]
            hint_prompts.append(tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=True))

        hint_inputs = tokenizer(hint_prompts, return_tensors="pt", padding=True).to(model.device)

        with torch.inference_mode():
            hint_generated = model.generate(
                **hint_inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=pad_id,
                top_k = 50,
                use_cache = True
            )

        if isinstance(hint_generated, dict) and "sequences" in hint_generated:
            hint_generated = hint_generated["sequences"]

        #hint_input_lens = hint_inputs["attention_mask"].sum(dim=1).tolist()
        hint_input_lens = hint_inputs["input_ids"].shape[1]
        for j, i in enumerate(incorrect_idx):
            seq = hint_generated[j, hint_input_lens:]
            txt = tokenizer.decode(seq, skip_special_tokens=True)
            r, pred = extract_reasoning_text(txt)
            reasoning_texts[i] = r
            predictions[i]     = pred  # not used for labels; we still train on gold

    keep_indices = [
        i for i in range(bsz)
        if (predictions[i] or "").strip().lower() == targets[i].strip().lower()
    ]

    # -------- 3) Build supervised targets (gold) and tokenize conversations --------
    input_ids_list, attention_masks_list, labels_list = [], [], []

    for i in keep_indices:
        q = questions[i]
        r_text = reasoning_texts[i] or ""   # make safe if None
        tgt = targets[i]

        convo = [
            few_shot_data[0],
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"{r_text}\n#### {tgt}"}
        ]
        ids = tokenizer.apply_chat_template(
            convo, tokenize=True, add_generation_prompt=False
        )
        input_ids_list.append(ids)
        attention_masks_list.append([1] * len(ids))
        labels_list.append(ids)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_masks_list,
        "labels": labels_list,
    }

if __name__ == "__main__":
    set_start_method("spawn")
    cfg = OmegaConf.load("generate_records.yaml")
    #model_name = 'meta-llama/Llama-3.2-3B-Instruct'
    model_name = cfg.model.model_name
    save_path = cfg.dataset.save_path
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    #model = AutoModelForCausalLM.from_pretrained(
    #model_name,
    #torch_dtype=torch.bfloat16,
    #device_map="cuda")
    model = AutoModelForCausalLM.from_pretrained(
    cfg.model.model_path,
    device_map=cfg.runtime.device_map,
    )
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    with open("few_shot_examples.json", "r") as f:
        few_shot_data = json.load(f)

    train_dataset = datasets.load_dataset("openai/gsm8k", "main", split="train",num_proc=8)
    print("load done")
    #train_dataset = train_dataset.select(range(10))
    train_dataset = train_dataset.map(
    tokenize_add_label_batched,
    batched=True,
    batch_size=cfg.map_args.batch_size,           # tune
    fn_kwargs={"few_shot_data": few_shot_data, "tokenizer":tokenizer, "model":model},
    remove_columns=list(train_dataset.features),
    num_proc=None,              # single GPU-using process
    cache_file_name= cfg.dataset.cache_file_name,
    writer_batch_size=cfg.map_args.writer_batch_size
    )
    print("processed")


    
    train_dataset.save_to_disk(save_path)
    print(f"Saved dataset to {save_path}")




