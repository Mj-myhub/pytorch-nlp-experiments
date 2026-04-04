"""
Text Completion Evaluation with Child-Directed Speech
=====================================================
Replication of text completion experiments from:
Jafari, M. (2021). How Children Accurately Predict the Integration of
Incoming Words into Phrase Structure. MSc thesis, University of Siena.

Evaluates GPT-2 on text completion using prompts derived from
child-directed speech (CDS) in the CHILDES database.
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import json
import math
from datetime import datetime


MODEL_CONFIGS = {
    "117M": "gpt2",
    "345M": "gpt2-medium",
    "774M": "gpt2-large",
}

CDS_PROMPTS = {
    "simple_declarative": [
        {"prompt": "The little boy is playing with", "context": "CDS declarative"},
        {"prompt": "Mommy is making dinner in the", "context": "CDS declarative"},
        {"prompt": "The dog is running in the", "context": "CDS declarative"},
        {"prompt": "The baby is sleeping in the", "context": "CDS declarative"},
        {"prompt": "Daddy went to the store to buy", "context": "CDS declarative"},
    ],
    "questions": [
        {"prompt": "What do you want to eat for", "context": "CDS question"},
        {"prompt": "Where did you put your", "context": "CDS question"},
        {"prompt": "Can you show me how to", "context": "CDS question"},
        {"prompt": "Do you want to go to the", "context": "CDS question"},
        {"prompt": "Why is the cat sitting on the", "context": "CDS question"},
    ],
    "imperatives": [
        {"prompt": "Please put your toys in the", "context": "CDS imperative"},
        {"prompt": "Come here and look at this", "context": "CDS imperative"},
        {"prompt": "Go wash your hands before", "context": "CDS imperative"},
        {"prompt": "Be careful with the", "context": "CDS imperative"},
    ],
    "auxless_child_speech": [
        {"prompt": "Me want", "context": "child auxless"},
        {"prompt": "Daddy go", "context": "child auxless"},
        {"prompt": "No like", "context": "child auxless"},
        {"prompt": "Want more", "context": "child auxless"},
        {"prompt": "Me do", "context": "child auxless"},
    ],
}


def load_model(model_size):
    model_name = MODEL_CONFIGS[model_size]
    print(f"Loading {model_size} model ({model_name})...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def compute_perplexity(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return math.exp(outputs.loss.item())


def generate_completion(model, tokenizer, prompt, max_new_tokens=20):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            num_return_sequences=3,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    completions = []
    for output in outputs:
        full_text = tokenizer.decode(output, skip_special_tokens=True)
        completion = full_text[len(prompt):].strip().split(".")[0].strip()
        completions.append(completion)
    return completions


def evaluate_completions(model, tokenizer, model_size):
    results = []
    for category, prompts in CDS_PROMPTS.items():
        print(f"\n--- {category.replace('_', ' ').title()} ---")
        for item in prompts:
            completions = generate_completion(model, tokenizer, item["prompt"])
            perplexity = compute_perplexity(model, tokenizer, item["prompt"])
            result = {
                "model_size": model_size,
                "category": category,
                "context": item["context"],
                "prompt": item["prompt"],
                "completions": completions,
                "prompt_perplexity": round(perplexity, 2),
            }
            results.append(result)
            print(f"  \"{item['prompt']}\" (ppl: {perplexity:.2f})")
            for i, c in enumerate(completions, 1):
                print(f"    {i}. {c}")
    return results


def run_experiment():
    print("=" * 60)
    print("Text Completion with Child-Directed Speech Prompts")
    print("Replication of Jafari (2021) - University of Siena")
    print("=" * 60)

    all_results = []
    for model_size in MODEL_CONFIGS:
        print(f"\nTesting {model_size} model")
        model, tokenizer = load_model(model_size)
        results = evaluate_completions(model, tokenizer, model_size)
        all_results.extend(results)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"results_text_completion_{timestamp}.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nSUMMARY")
    for model_size in MODEL_CONFIGS:
        model_results = [r for r in all_results if r["model_size"] == model_size]
        avg_ppl = sum(r["prompt_perplexity"] for r in model_results) / len(model_results)
        print(f"  {model_size}: {len(model_results)} prompts, avg perplexity: {avg_ppl:.2f}")


if __name__ == "__main__":
    run_experiment()
