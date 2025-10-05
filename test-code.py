"""
def get_preprocessed_dataset(tokenizer,model):
    # Load dataset from Hugging Face
    dataset = datasets.load_dataset("openai/gsm8k", 'main', streaming=True)

    #dataset = dataset["train"]
    #dataset = dataset.select(range(20))
    train_dataset = [x for i, x in zip(range(20), dataset["train"])]
    #print(train_dataset)

    # Split the dataset into training and validation sets
    #train_dataset, val_dataset = dataset.train_test_split(test_size=0.1, seed=42).values()  # Split 20% for validation

    with open("few_shot_examples.json", "r") as f:
        few_shot_data = json.load(f)
    
    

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

    # Apply the tokenize_add_label function to each dataset
    #train_dataset = train_dataset.map(tokenize_add_label, remove_columns=list(train_dataset.features))
    #val_dataset = val_dataset.map(tokenize_add_label, remove_columns=list(val_dataset.features))
    for sample in train_dataset:
        tokenize_add_label(sample=sample)

    return train_dataset#, val_dataset
"""