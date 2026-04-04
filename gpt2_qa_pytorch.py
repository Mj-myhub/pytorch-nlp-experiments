"""
GPT-2 Wh-Question Answering Experiment
=======================================
Replication of wh-question answering experiments from:
Jafari, M. (2021). How Children Accurately Predict the Integration of
Incoming Words into Phrase Structure. MSc thesis, University of Siena.

Tests GPT-2 (117M, 345M, 774M) on subject/object wh-questions
using child-directed speech patterns from CHILDES.
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import json
from datetime import datetime


# Model configurations matching thesis experiments
MODEL_CONFIGS = {
    "117M": "gpt2",
    "345M": "gpt2-medium",
    "774M": "gpt2-large",
}

# Wh-question test sets based on CHILDES data (Bliss corpus - Willie, age 6;1)
WH_QUESTIONS = {
    "subject_questions": [
        {"question": "Who ate the cookie?", "expected": "the boy", "type": "subject"},
        {"question": "Who opened the door?", "expected": "the girl", "type": "subject"},
        {"question": "Who broke the vase?", "expected": "the cat", "type": "subject"},
        {"question": "What fell on the floor?", "expected": "the cup", "type": "subject"},
        {"question": "Who is sleeping?", "expected": "the baby", "type": "subject"},
    ],
    "object_questions": [
        {"question": "What did mommy buy?", "expected": "a toy", "type": "object"},
        {"question": "What did daddy fix?", "expected": "the car", "type": "object"},
        {"question": "What did the boy eat?", "expected": "the apple", "type": "object"},
        {"question": "What did she draw?", "expected": "a house", "type": "object"},
        {"question": "What did he find?", "expected": "a ball", "type": "object"},
    ],
    "who_questions": [
        {"question": "Who did the teacher help?", "expected": "the student", "type": "who-object"},
        {"question": "Who did mommy call?", "expected": "daddy", "type": "who-object"},
        {"question": "Who did the dog chase?", "expected": "the cat", "type": "who-object"},
    ],
}


def load_model(model_size: str):
    """Load GPT-2 model and tokenizer for specified size."""
    model_name = MODEL_CONFIGS[model_size]
    print(f"Loading {model_size} model ({model_name})...")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate_answer(model, tokenizer, question, max_new_tokens=30):
    """Generate an answer to a wh-question using GPT-2."""
    prompt = "Q: " + question + "\nA:"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            max_new_tokens=max_new_tokens,
            num_return_sequences=1,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = full_output.slice(prompt.length).trim()
    answer = answer.split(".")[0].split("\n")[0].trim()
    return answer


def evaluate_question_type(model, tokenizer, questions, model_size):
    """Evaluate model on a set of questions."""
    results = []
    for item in questions:
        answer = generate_answer(model, tokenizer, item["question"])
        result = {
            "model_size": model_size,
            "question": item["question"],
            "expected": item["expected"],
            "generated": answer,
            "question_type": item["type"],
        }
        results.append(result)
        print(f"  Q: {item['question']}")
        print(f"  A: {answer} (expected: {item['expected']})")
    return results


def run_experiment():
    """Run the full wh-question experiment across all model sizes."""
    print("=" * 60)
    print("GPT-2 Wh-Question Answering Experiment")
    print("Replication of Jafari (2021) - University of Siena")
    print("=" * 60)

    all_results = []
    for model_size in MODEL_CONFIGS:
        print(f"\nTesting {model_size} model")
        model, tokenizer = load_model(model_size)
        for q_type, questions in WH_QUESTIONS.items():
            print(f"\n--- {q_type.replace('_', ' ').title()} ---")
            results = evaluate_question_type(model, tokenizer, questions, model_size)
            all_results.extend(results)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"results_wh_questions_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    print("\nSUMMARY")
    for model_size in MODEL_CONFIGS:
        model_results = [r for r in all_results if r["model_size"] == model_size]
        print(f"  {model_size}: {len(model_results)} questions tested")


if __name__ == "__main__":
    run_experiment()
