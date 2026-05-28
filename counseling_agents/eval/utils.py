import random
import numpy as np
# import torch
import math
import argparse
import json
import re
import os
import csv

def set_random_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    #torch.manual_seed(seed)
    #torch.cuda.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False

def save_jsonl(data: list, file_path: str):
    with open(file_path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def save_dict_lists_to_csv(data: dict[str, list], file_path: str):
    if not data:
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step"])
        return

    headers = list(data.keys())
    max_rows = max((len(values) for values in data.values()), default=0)

    with open(file_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *headers])

        for step in range(max_rows):
            row = [step]
            for header in headers:
                values = data.get(header, [])
                row.append(values[step] if step < len(values) else "")
            writer.writerow(row)

def replace_none_with_mean(batch):
    valid_values = [x for x in batch if x is not None]
    if not valid_values:
        raise ValueError("All scores are None!!! Please check your judge prompt!")
    mean_value = np.mean(valid_values)
    result = [x if x is not None else mean_value for x in batch]

    return result

def extract_score(output, max_score: int = 5):
    try:
        if not output:
            print(f"WARNING: Empty output from Gemini")
            return None

        # Pattern 1: "Score: X" (with optional markdown bold/whitespace)
        match = re.search(r'\*{0,2}[Ss]core\*{0,2}\s*[:\-]\s*\*{0,2}(\d+)\*{0,2}', output)
        if match:
            score = int(match.group(1))
            if max_score == 10 and score == 0:
                return 0.0
            if max_score == 5 and 1 <= score <= 5:
                return float(score)
            if max_score == 10 and 1 <= score <= 10:
                return float(score)

        # Pattern 2: "X/5" or "X out of 5"
        match = re.search(r'\b([1-5])\s*(?:/|out of)\s*5\b', output, re.IGNORECASE)
        if match and max_score == 5:
            return float(match.group(1))
        # Pattern 2b: "X/10" or "X out of 10"
        match = re.search(r'\b(\d{1,2})\s*(?:/|out of)\s*10\b', output, re.IGNORECASE)
        if match and max_score == 10:
            score = int(match.group(1))
            if score == 0:
                return 0.0
            if 1 <= score <= 10:
                return float(score)

        # Pattern 3: last standalone digit on its own line
        for line in reversed(output.splitlines()):
            line = line.strip().strip('*').strip()
            if max_score == 5 and line in ('1', '2', '3', '4', '5'):
                return float(line)
            if max_score == 10 and line in ('0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10'):
                return float(line)

        print(f"WARNING: Could not extract score from Gemini output:")
        print(f"Output: {output[:300]}...")
        return None

    except Exception as e:
        print(f"ERROR extracting score: {e}")
        print(f"Output: {output[:200] if output else 'None'}...")
        return None

def calculate_final_scores(judge_scores, weights: dict = None, score_maxes: dict[str, float] = None) -> list[dict]:
    """
    For each sample, compute arithmetic mean, harmonic mean, and geometric mean
    across the evaluated criteria, normalized to [0, 1].

    Returns a list of dicts: [{"mean": float, "harmonic": float, "geometric": float}, ...]
    """
    dimensions = list(judge_scores.keys())
    if not dimensions:
        return []
    if score_maxes is None:
        score_maxes = {dimension: 5.0 for dimension in dimensions}

    num_samples = len(judge_scores[dimensions[0]])
    all_scores = []

    for i in range(num_samples):
        if weights:
            total_weight = sum(weights.get(d, 1) for d in dimensions)
            values = [
                (judge_scores[d][i] / score_maxes.get(d, 5.0), weights.get(d, 1))
                for d in dimensions
                if judge_scores[d][i] is not None and judge_scores[d][i] > 0
            ]
            if not values:
                all_scores.append({"mean": 0.0, "harmonic": 0.0, "geometric": 0.0})
                continue
            n = sum(w for _, w in values)
            mean = sum(v * w for v, w in values) / n
            harmonic = n / sum(w / v for v, w in values)
            geometric = math.exp(sum(w * math.log(v) for v, w in values) / n)
        else:
            values = [
                judge_scores[d][i] / score_maxes.get(d, 5.0)
                for d in dimensions
                if judge_scores[d][i] is not None and judge_scores[d][i] > 0
            ]
            if not values:
                all_scores.append({"mean": 0.0, "harmonic": 0.0, "geometric": 0.0})
                continue
            n = len(values)
            mean = sum(values) / n
            harmonic = n / sum(1.0 / v for v in values)
            geometric = math.pow(math.prod(values), 1.0 / n)

        all_scores.append({
            "mean": round(mean, 4),
            "harmonic": round(harmonic, 4),
            "geometric": round(geometric, 4),
        })

    return all_scores

def save_args_to_json(args: argparse.Namespace, output_path: str = None) -> str:
    args_dict = vars(args)

    with open(os.path.join(output_path, "args.json"), 'w', encoding='utf-8') as f:
        json.dump(args_dict, f, indent=2, ensure_ascii=False, default=str)

def parse_model_output(output_data):
    text = ""
    if isinstance(output_data, str):
        text = output_data
    elif isinstance(output_data, list):
        if len(output_data) > 0 and isinstance(output_data[-1], dict):
            text = output_data[-1].get('content', '')
        else:
            text = str(output_data)
    elif isinstance(output_data, dict):
        text = output_data.get('content', '')
    else:
        text = str(output_data)

    pattern = r'#\s*Analysis\s*(.*?)\s*#\s*Response\s*(.*)'

    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)

    if match:
        analysis_content = match.group(1).strip()
        response_content = match.group(2).strip()
    else:
        analysis_content = ""
        response_content = ""

    return analysis_content, response_content

def extract_features(all_completions):
    all_responses = []
    all_analysis = []
    for completion in all_completions:
        analysis, response = parse_model_output(completion)
        all_analysis.append(analysis)
        all_responses.append(response)
    return all_analysis, all_responses
