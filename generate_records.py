import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import copy
from torch.utils.data import Dataset
from tqdm import tqdm

def extract_reasoning_text(response):
    reasoning_text = []
    output_prediction = ""

    for line in response.splitlines():
        if "####" in line:
            # Split at ####
            parts = line.split("####", 1)
            reasoning_text.append(parts[0].strip())   # text before ####
            output_prediction = parts[1].strip()      # text after ####
            break
        else:
            reasoning_text.append(line)

    reasoning_text = "\n".join(reasoning_text)

    return reasoning_text,output_prediction



def tokenize_add_label(sample,few_shot_data):
    question = sample["question"] + "\n"
    answer = sample["answer"]
    #print(few_shot_data)
    user_prompt = copy.deepcopy(few_shot_data)
    new_prompt = {"role" : "user" , "content" : f"{question}"}
    user_prompt.append(new_prompt)
    #print(user_prompt)
    prompt = tokenizer.apply_chat_template(user_prompt, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    #print(response)

    reasoning_text, output_prediction = extract_reasoning_text(response)

    output_target = ""

    for line in answer.splitlines():
        if "####" in line:
        # Split at ####
            parts = line.split("####", 1)
            output_target = parts[-1].strip()      # text after ####
            break

    correct = output_prediction.lower() == output_target.lower()
    #print(correct)
    #print(output_target)

    if not correct:
        user_prompt = copy.deepcopy(few_shot_data)
        user_prompt.append({"role" : "user" , "content" : f"{question} Hint: {output_target}"})
        prompt = tokenizer.apply_chat_template(user_prompt, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True
            )                

        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        #print(response)

        reasoning_text, output_prediction = extract_reasoning_text(response)

    sample_output = [{"role" : "user" , "content" : f"{question}"}, {"role": "assistant", "content":f"{reasoning_text}\n#### {output_target}"}]
    #print(sample_output)
    #print(sample_output)
    del user_prompt
    #user_prompt = user_prompt[:-1]
    #print(sample_output)

    sample_output = tokenizer.apply_chat_template(sample_output, tokenize=True, add_generation_prompt=False)
    #print(sample_output)
    sample = {
        "input_ids": sample_output,
        "attention_mask": [1] * len(sample_output),
        "labels": sample_output
    }

    return sample



class ConcatDataset(Dataset):
    def __init__(self, dataset, chunk_size=4096):
        self.dataset = dataset
        self.chunk_size = chunk_size

        with open("few_shot_examples.json", "r") as f:
            few_shot_data = json.load(f)

        self.samples = []
        buffer = {
            "input_ids": [],
            "attention_mask": [],
            "labels": []
            }

        for sample in tqdm(self.dataset, desc="Preprocessing dataset", dynamic_ncols=True):

            sample = tokenize_add_label(sample, few_shot_data=few_shot_data)
            
            buffer = {k: v + sample[k] for k,v in buffer.items()}

            while len(next(iter(buffer.values()))) > self.chunk_size:
                self.samples.append({k: v[:self.chunk_size] for k,v in buffer.items()})
                buffer = {k: v[self.chunk_size:] for k,v in buffer.items()}

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)



if __name__ == '__main__':
    model_name = 'meta-llama/Llama-3.2-3B-Instruct'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda")
    #dataset = datasets.load_dataset("openai/gsm8k", 'main', split="train",num_proc=8)

    #with open("few_shot_examples.json", "r") as f:
    #    few_shot_data = json.load(f)

    #dataset = dataset["train"]
    #dataset = dataset.select(range(100))

    # Split the dataset into training and validation sets
    #train_dataset, val_dataset = dataset.train_test_split(test_size=0.1, seed=42).values()
    #train_dataset = train_dataset.map(tokenize_add_label, fn_kwargs={"few_shot_data":few_shot_data}, remove_columns=list(train_dataset.features)) 


    dataset = datasets.load_dataset("openai/gsm8k", 'main', streaming=True, split="train")
    train_dataset = ConcatDataset(dataset)
    #for x in train_dataset:
    #    print(x)


