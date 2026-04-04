"""
Morphological Generalisation Test (Berko's Wug Test)
====================================================
Replication of morphological generalisation experiments from:
Jafari, M. (2021). How Children Accurately Predict the Integration of
Incoming Words into Phrase Structure. MSc thesis, University of Siena.

Tests GPT-2 models on their ability to apply morphological rules
to novel (nonsense) words, following Berko (1958).
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import json
from datetime import datetime


MODEL_CONFIGS = {
    "117M": "gpt2",
    "345M": "gpt2-medium",
    "774M": "gpt2-large",
}

WUG_TEST_ITEMS = {
    "plural": [
        {"prompt": "This is a wug. Now there are two of them. There are two", "expected": "wugs", "rule": "plural -s"},
        {"prompt": "This is a blick. Now there are two of them. There are two", "expected": "blicks", "rule": "plural -s"},
        {"prompt": "This is a niz. Now there are two of them. There are two", "expected": "nizzes", "rule": "plural -es"},
        {"prompt": "This is a gutch. Now there are two of them. There are two", "expected": "gutches", "rule": "plural -es"},
        {"prompt": "This is a tass. Now there are two of them. There are two", "expected": "tasses", "rule": "plural -es"},
    ],
    "past_tense": [
        {"prompt": "This man knows how to gling. Yesterday he", "expected": "glinged", "rule": "past -ed"},
        {"prompt": "This man knows how to spow. Yesterday he", "expected": "spowed", "rule": "past -ed"},
        {"prompt": "This man knows how to mot. Yesterday he", "expected": "motted", "rule": "past -ed"},
    ],
    "progressive": [
        {"prompt": "This man knows how to zib. Right now he is", "expected": "zibbing", "rule": "progressive -ing"},
        {"prompt": "This man knows how to loodge. Right now he is", "expected": "loodging", "rule": "progressive -ing"},
    ],
    "possessive": [
        {"prompt": "This is a wug. This hat belongs to the wug. It is the", "expected": "wug's", "rule": "possessive -'s"},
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


def generate_completion(model, tokenizer, prompt, max_new_tokens=5):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    completion = full_output[len(prompt):].strip()
    completion = completion.split()[0] if completion.split() else ""
    completion = completion.rstrip(".,!?;:")
    return completion


def check_morphological_rule(generated, expected, rule):
    generated = generated.lower().strip()
    expected = expected.lower().strip()
    if generated == expected:
        return True
    if "plural" in rule and generated.endswith("s"):
        return True
    if "past" in rule and generated.endswith("ed"):
        return True
    if "progressive" in rule and generated.endswith("ing"):
        return True
    if "possessive" in rule and "'s" in generated:
        return True
    return False


def evaluate_morphology(model, tokenizer, model_size):
    results = []
    for category, items in WUG_TEST_ITEMS.items():
        print(f"\n--- {category.replace('_', ' ').title()} ---")
        for item in items:
            generated = generate_completion(model, tokenizer, item["prompt"])
            correct = check_morphological_rule(generated, item["expected"], item["rule"])
            result = {
                "model_size": model_size,
                "category": category,
                "rule": item["rule"],
                "expected": item["expected"],
                "generated": generated,
                "correct_rule": correct,
            }
            results.append(result)
            status = "PASS" if correct else "FAIL"
            print(f"  [{status}] {item['rule']}: expected={item['expected']}, got={generated}")
    return results


def run_experiment():
    print("=" * 60)
    print("Morphological Generalisation Test (Berko's Wug Test)")
    print("Replication of Jafari (2021) - University of Siena")
    print("=" * 60)

    all_results = []
    for model_size in MODEL_CONFIGS:
        print(f"\nTesting {model_size} model")
        model, tokenizer = load_model(model_size)
        results = evaluate_morphology(model, tokenizer, model_size)
        all_results.extend(results)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"results_morphology_{timestamp}.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\nSUMMARY")
    for model_size in MODEL_CONFIGS:
        model_results = [r for r in all_results if r["model_size"] == model_size]
        correct = sum(1 for r in model_results if r["correct_rule"])
        total = len(model_results)
        print(f"  {model_size}: {correct}/{total} ({100*correct/total:.0f}%)")


if __name__ == "__main__":
    run_experiment()
