from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

SEED = 42
OUTPUT_PATH = Path("artifacts/benchmark_prompts.jsonl")


def sample_rows(ds: Any, n: int, rng: random.Random) -> List[Dict[str, Any]]:
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    return [ds[i] for i in indices[:n]]


def build_mmlu(n: int, rng: random.Random) -> List[Dict[str, Any]]:
    ds = load_dataset("cais/mmlu", "all", split="test")
    letters = ["A", "B", "C", "D"]
    rows = []
    for idx, item in enumerate(sample_rows(ds, n, rng), start=1):
        choices = "\n".join(
            f"{letters[i]}. {choice}" for i, choice in enumerate(item["choices"])
        )
        prompt = (
            "Answer the following multiple-choice question. "
            "Respond with ONLY the single letter (A, B, C, or D) of the correct option.\n\n"
            f"Question: {item['question']}\n{choices}"
        )
        rows.append(
            {
                "prompt_id": f"factual_qa_{idx:03d}",
                "category": "factual_qa",
                "source": f"cais/mmlu:{item['subject']}",
                "prompt": prompt,
                "expected_format": "text",
                "ground_truth": {"letter": letters[item["answer"]]},
            }
        )
    return rows


def build_gsm8k(n: int, rng: random.Random) -> List[Dict[str, Any]]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for idx, item in enumerate(sample_rows(ds, n, rng), start=1):
        final_num = item["answer"].split("####")[-1].strip().replace(",", "")
        prompt = (
            "Solve the following math problem. "
            "End your response with '#### <number>' where <number> is the final numeric answer.\n\n"
            f"{item['question']}"
        )
        rows.append(
            {
                "prompt_id": f"math_reasoning_{idx:03d}",
                "category": "math_reasoning",
                "source": "openai/gsm8k",
                "prompt": prompt,
                "expected_format": "text",
                "ground_truth": {"answer": final_num},
            }
        )
    return rows


def build_mbpp(n: int, rng: random.Random) -> List[Dict[str, Any]]:
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    rows = []
    for idx, item in enumerate(sample_rows(ds, n, rng), start=1):
        prompt = (
            "Write a Python function to solve the following task. "
            "Return only valid Python code inside a ```python code block.\n\n"
            f"Task: {item['prompt']}\n"
            f"Example test: {item['test_list'][0]}"
        )
        rows.append(
            {
                "prompt_id": f"code_reasoning_{idx:03d}",
                "category": "code_reasoning",
                "source": "google-research-datasets/mbpp",
                "prompt": prompt,
                "expected_format": "code",
                "ground_truth": {
                    "test_list": item["test_list"],
                    "test_imports": item.get("test_imports", []),
                },
            }
        )
    return rows


def build_ifeval(n: int, rng: random.Random) -> List[Dict[str, Any]]:
    ds = load_dataset("google/IFEval", split="train")
    rows = []
    for idx, item in enumerate(sample_rows(ds, n, rng), start=1):
        instruction_ids = item["instruction_id_list"]
        is_json = any("json" in inst.lower() for inst in instruction_ids)
        rows.append(
            {
                "prompt_id": f"strict_format_{idx:03d}",
                "category": "strict_format",
                "source": "google/IFEval",
                "prompt": item["prompt"],
                "expected_format": "json" if is_json else "text",
                "ground_truth": {
                    "instruction_id_list": instruction_ids,
                    "kwargs": item["kwargs"],
                },
            }
        )
    return rows


def main() -> None:
    rng = random.Random(SEED)
    all_rows: List[Dict[str, Any]] = []
    all_rows.extend(build_mmlu(150, rng))
    all_rows.extend(build_gsm8k(75, rng))
    all_rows.extend(build_mbpp(75, rng))
    all_rows.extend(build_ifeval(100, rng))

    # Shuffle final order so categories are interleaved during the sweep
    rng.shuffle(all_rows)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_rows)} prompts to {OUTPUT_PATH}")
    counts: Dict[str, int] = {}
    for r in all_rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    print("Category counts:", counts)


if __name__ == "__main__":
    main()
