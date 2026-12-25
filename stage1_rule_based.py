print("Importing libraries & loading model...")
import json
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype = torch.float16)

model.eval()

def autoregressive(prompt, max_new_tokens=40):
    input_ids = tokenizer(prompt, return_tensors ="pt")["input_ids"]

    past_key_values = None
    current_input = input_ids

    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs = model(current_input, past_key_values = past_key_values, use_cache=True)
        past_key_values = outputs.past_key_values
        next_token_id = torch.argmax(outputs.logits[0, -1, :]).item()
        if next_token_id == tokenizer.eos_token_id:
            break
        current_input = torch.tensor([[next_token_id]])
        input_ids = torch.cat([input_ids, current_input], dim=1)
        
    prompt_len = len(tokenizer(prompt)["input_ids"])
    new_tokens = input_ids[0][prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

def check_exact_match(output, expected):
    normalized_output = output.strip().lower().rstrip(".")
    normalized_expected = expected.strip().lower()
    return normalized_output == normalized_expected


def check_contains(output, expected):
    return expected.strip().lower() in output.strip().lower()


def run_rule_based_eval(dataset_path):
    with open(dataset_path) as f:
        dataset = json.load(f)

    results = []
    for case in dataset:
        if case["type"] not in ("exact_match", "contains"):
            continue  # Skip judge cases -- handled in Stage 2

        output = autoregressive(case["prompt"])

        if case["type"] == "exact_match":
            passed = check_exact_match(output, case["expected"])
        else:
            passed = check_contains(output, case["expected"])

        results.append({
            "id": case["id"],
            "type": case["type"],
            "prompt": case["prompt"],
            "expected": case["expected"],
            "actual_output": output,
            "passed": passed,
        })

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {case['id']}: expected '{case['expected']}' -> got '{output.strip()[:60]}'")

    return results


if __name__ == "__main__":
    run_label = sys.argv[1] if len(sys.argv) > 1 else "latest"

    results = run_rule_based_eval("golden_dataset.json")

    total = len(results)
    passed = sum(r["passed"] for r in results)
    print("\n--- Summary ---")
    print(f"Rule-based checks: {passed}/{total} passed")

    filename = f"results_stage1_{run_label}.json"
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {filename}")