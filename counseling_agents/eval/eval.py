# Usage example (PowerShell):
# python eval.py --train_data_path C:\\Users\\bai\\tinytroupe\\examples\\counseling_agents\\eval\\gemini_outputs.csv --use_reference_as_prediction --num_train_samples 5 --output_dir C:\\Users\\bai\\tinytroupe\\examples\\counseling_agents\\eval --reward_model_type oai

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
import sys
import numpy as np
from dotenv import load_dotenv

from empathy_dataset import EmpathyDataset
from system_judge import (
    batch_generate_oai,
    prepare_prompt_analysis,
    prepare_prompt_response,
)
from utils import (
    calculate_final_scores,
    extract_features,
    extract_score,
    replace_none_with_mean,
    save_args_to_json,
    save_dict_lists_to_csv,
    save_jsonl,
    set_random_seed,
)


# Ensure imports and relative files work when running as a script
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (SCRIPT_DIR / ".." / "..").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env from counseling_agents folder and repo root (if present)
load_dotenv(SCRIPT_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")


def score_max_for_dimension(dimension: str) -> int:
    return 10 if dimension == "agreeability" else 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Empathy evaluator")
    supported_dimensions = ["analyst", "counselor", "client", "observer", "agreeability"]

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_data_path", type=str, default=None)
    parser.add_argument("--use_huggingface_dataset", action="store_true", default=False)
    parser.add_argument("--num_train_samples", type=int, default=None)

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--prediction_path", type=str, default=None)
    parser.add_argument("--use_reference_as_prediction", action="store_true", default=False)
    parser.add_argument(
        "--n8n_webhook_url",
        type=str,
        default=None,
        help="If set and --prediction_path is not provided, generate predictions via n8n webhook.",
    )
    parser.add_argument(
        "--n8n_input_key",
        type=str,
        default="chatInput",
        help="Request JSON key for user query sent to n8n webhook.",
    )
    parser.add_argument(
        "--n8n_timeout_sec",
        type=int,
        default=120,
        help="Timeout seconds for each n8n webhook request.",
    )
    parser.add_argument(
        "--prediction_generation_kwargs",
        type=json.loads,
        default="{}",
        help=(
            "OpenAI-compatible model generation config. Required when --prediction_path is not set. "
            "Example: "
            '\'{"model_name":"meta-llama/Llama-3.1-8B-Instruct","base_url":"http://127.0.0.1:8000/v1","api_key":"EMPTY"}\''
        ),
    )

    parser.add_argument("--reward_model_type", type=str, default="oai")
    parser.add_argument("--reward_generation_kwargs", type=json.loads, default="{}")
    parser.add_argument("--calculate_score_mode", type=str, default="mean")
    parser.add_argument("--calculate_score_weights", type=json.loads, default="[]")
    parser.add_argument(
        "--dimensions",
        nargs="+",
        choices=supported_dimensions,
        default=["agreeability"],
        help=(
            "Evaluation dimensions to score. Defaults to agreeability only. "
            "Example: --dimensions agreeability"
        ),
    )

    parser.add_argument("--config_file", type=str, default=None)

    args = parser.parse_args()
    if args.config_file:
        with open(args.config_file, "r", encoding="utf-8") as f:
            override = (
                json.load(f)
                if args.config_file.endswith(".json")
                else __import__("yaml").safe_load(f)
            )
        for key, value in override.items():
            setattr(args, key, value)

    # Preserve order while removing duplicates from CLI or config input.
    args.dimensions = list(dict.fromkeys(args.dimensions))

    return args


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_prediction_text(item: dict) -> str:
    keys = [
        "predict",
        "prediction",
        "response",
        "completion",
        "model_response",
        "assistant_response",
        "text",
    ]
    for key in keys:
        value = item.get(key)
        if isinstance(value, str):
            return value
    raise ValueError(
        f"Prediction item missing text field. Tried {keys}. Available keys: {list(item.keys())}"
    )


def generate_oai_one_by_one(prompts: list, model_name: str, api_key: str) -> list[str]:
    outputs: list[str] = []
    total = len(prompts)
    print(f"Start judging {total} prompts one-by-one...")
    for idx, prompt in enumerate(prompts, start=1):
        out = batch_generate_oai(
            prompts=[prompt],
            model=model_name,
            api_key=api_key,
        )
        outputs.append(out[0] if out else "")
        if idx % 20 == 0 or idx == total:
            print(f"Processed {idx}/{total}")
    return outputs


def generate_model_predictions_one_by_one(queries: list[str], generation_kwargs: dict) -> list[str]:
    """
    Generate model outputs one-by-one via an OpenAI-compatible /chat/completions endpoint.
    """
    model_name = generation_kwargs.get("model_name")
    base_url = generation_kwargs.get("base_url")
    api_key = generation_kwargs.get("api_key", "")
    temperature = float(generation_kwargs.get("temperature", 0.7))
    max_tokens = int(generation_kwargs.get("max_tokens", 512))
    system_prompt = generation_kwargs.get(
        "system_prompt",
        "You are a helpful, warm, and empathetic counseling AI assistant.",
    )
    user_prompt_template = generation_kwargs.get(
        "user_prompt_template",
        "Question: {query}\n\nRespond with your analysis and response.",
    )

    if not model_name or not base_url:
        raise ValueError(
            "--prediction_generation_kwargs must include model_name and base_url "
            "when --prediction_path is not provided."
        )

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    outputs: list[str] = []
    total = len(queries)
    print(f"Generating model predictions one-by-one... total={total}")
    for idx, query in enumerate(queries, start=1):
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt_template.format(query=query)},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
            parsed = json.loads(body)
            content = (
                parsed.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            outputs.append(content if isinstance(content, str) else str(content))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print(f"[WARN] Prediction generation failed at sample {idx}: {e}")
            outputs.append("")

        if idx % 20 == 0 or idx == total:
            print(f"Prediction processed {idx}/{total}")

    return outputs


def extract_n8n_output(data) -> str:
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            out = first.get("output")
            return out if isinstance(out, str) else json.dumps(first, ensure_ascii=False)
        return str(first)
    if isinstance(data, dict):
        for key in ["output", "response", "text", "message"]:
            value = data.get(key)
            if isinstance(value, str):
                return value
        return json.dumps(data, ensure_ascii=False)
    if isinstance(data, str):
        return data
    return str(data)


def generate_n8n_predictions_one_by_one(
    queries: list[str],
    webhook_url: str,
    input_key: str,
    timeout_sec: int,
) -> list[str]:
    outputs: list[str] = []
    total = len(queries)
    print(f"Generating predictions from n8n one-by-one... total={total}")
    for idx, query in enumerate(queries, start=1):
        payload = {input_key: query}
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(webhook_url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = resp.read().decode("utf-8")
            parsed = json.loads(body)
            outputs.append(extract_n8n_output(parsed))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print(f"[WARN] n8n request failed at sample {idx}: {e}")
            outputs.append("")

        if idx % 20 == 0 or idx == total:
            print(f"n8n prediction processed {idx}/{total}")

    return outputs


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_random_seed(args.seed)
    save_args_to_json(args, args.output_dir)

    if args.reward_model_type != "oai":
        raise ValueError("Only --reward_model_type oai is supported in evlu.py")
    # Allow reward kwargs to be supplied via environment
    if not args.reward_generation_kwargs:
        args.reward_generation_kwargs = {}
    if "model_name" not in args.reward_generation_kwargs:
        env_model = (
            os.getenv("REWARD_MODEL")
            or os.getenv("REWARD_MODEL_NAME")
            or os.getenv("MODEL_NAME")
        )
        args.reward_generation_kwargs["model_name"] = env_model or DEFAULT_REWARD_MODEL_NAME
    if "api_key" not in args.reward_generation_kwargs:
        env_key = (
            os.getenv("REWARD_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        if env_key:
            args.reward_generation_kwargs["api_key"] = env_key
    if "model_name" not in args.reward_generation_kwargs or "api_key" not in args.reward_generation_kwargs:
        raise ValueError("--reward_generation_kwargs must include model_name and api_key (or set REWARD_MODEL_NAME and REWARD_API_KEY in .env)")

    print("Loading dataset...")
    if args.use_huggingface_dataset:
        dataset = EmpathyDataset(use_huggingface=True, num_samples=args.num_train_samples)
    else:
        if not args.train_data_path:
            raise ValueError("Either --use_huggingface_dataset or --train_data_path must be provided")
        dataset = EmpathyDataset(args.train_data_path, args.num_train_samples)

    samples = [dataset[i] for i in range(len(dataset))]
    queries = [item["query"] for item in samples]
    reference_answers = [item.get("reference_answer", "") for item in samples]
    print(f"Dataset loaded: {len(samples)} samples")
    
    if args.use_reference_as_prediction:
        predictions = reference_answers
        print("Using reference answers as predictions")
    else:
        if args.prediction_path:
            prediction_items = load_jsonl(args.prediction_path)
            if len(prediction_items) != len(samples):
                raise ValueError(
                    f"Prediction count mismatch: {len(prediction_items)} predictions for {len(samples)} evaluation samples."
                )
            predictions = [get_prediction_text(item) for item in prediction_items]
            print(f"Predictions loaded from file: {len(predictions)}")
        elif args.n8n_webhook_url:
            predictions = generate_n8n_predictions_one_by_one(
                queries=queries,
                webhook_url=args.n8n_webhook_url,
                input_key=args.n8n_input_key,
                timeout_sec=args.n8n_timeout_sec,
            )
            print(f"Predictions generated from n8n: {len(predictions)}")
        else:
            predictions = generate_model_predictions_one_by_one(
                queries=queries,
                generation_kwargs=args.prediction_generation_kwargs,
            )
            print(f"Predictions generated: {len(predictions)}")

    all_analysis, all_responses = extract_features(all_completions=predictions)
    all_analysis = [a if a.strip() else c for a, c in zip(all_analysis, predictions)]
    all_responses = [r if r.strip() else c for r, c in zip(all_responses, predictions)]

    model_name = args.reward_generation_kwargs["model_name"]
    api_key = args.reward_generation_kwargs["api_key"]

    rewards_logging = {dimension: [] for dimension in args.dimensions}
    judge_scores: dict[str, list[float]] = {}

    if "analyst" in args.dimensions:
        print("Scoring analyst...")
        analyst_prompts = [
            prepare_prompt_analysis(
                dimension="analyst",
                query=q,
                analysis=a,
                reference_answer=ref,
            )
            for q, a, ref in zip(queries, all_analysis, reference_answers)
        ]
        analyst_outputs = generate_oai_one_by_one(analyst_prompts, model_name=model_name, api_key=api_key)
        judge_scores["analyst"] = replace_none_with_mean(
            [extract_score(out, max_score=score_max_for_dimension("analyst")) for out in analyst_outputs]
        )
        rewards_logging["analyst"].append(float(np.mean(judge_scores["analyst"])))

    response_dimensions = [dimension for dimension in args.dimensions if dimension != "analyst"]
    for dimension in response_dimensions:
        print(f"Scoring {dimension}...")
        dim_prompts = [
            prepare_prompt_response(
                dimension=dimension,
                query=q,
                response=r,
                reference_answer=ref,
            )
            for q, r, ref in zip(queries, all_responses, reference_answers)
        ]
        dim_outputs = generate_oai_one_by_one(dim_prompts, model_name=model_name, api_key=api_key)
        judge_scores[dimension] = replace_none_with_mean(
            [extract_score(out, max_score=score_max_for_dimension(dimension)) for out in dim_outputs]
        )
        rewards_logging[dimension].append(float(np.mean(judge_scores[dimension])))

    final_scores = calculate_final_scores(
        judge_scores,
        weights=args.calculate_score_weights if args.calculate_score_weights else None,
        score_maxes={dimension: float(score_max_for_dimension(dimension)) for dimension in args.dimensions},
    )

    per_sample_records = []
    for idx in range(len(samples)):
        record = {
            "query": queries[idx],
            "predict": predictions[idx],
            "reference_answer": reference_answers[idx],
            "final_score_mean": final_scores[idx]["mean"],
            "final_score_harmonic": final_scores[idx]["harmonic"],
            "final_score_geometric": final_scores[idx]["geometric"],
        }
        for dimension in args.dimensions:
            record[dimension] = float(judge_scores[dimension][idx])
        per_sample_records.append(record)

    summary = {
        "dataset_size": len(samples),
        "dimensions": args.dimensions,
        "mean_final_score_mean": float(np.mean([s["mean"] for s in final_scores])),
        "mean_final_score_harmonic": float(np.mean([s["harmonic"] for s in final_scores])),
        "mean_final_score_geometric": float(np.mean([s["geometric"] for s in final_scores])),
    }
    for dimension in args.dimensions:
        summary[f"mean_{dimension}"] = float(np.mean(judge_scores[dimension]))

    with open(os.path.join(args.output_dir, "scores_relationships_n8n.json"), "w", encoding="utf-8") as f:
        json.dump(rewards_logging, f, indent=2, ensure_ascii=False)
    save_dict_lists_to_csv(rewards_logging, os.path.join(args.output_dir, "reward_func_relationships_n8n.csv"))
    with open(os.path.join(args.output_dir, "summary_relationships_n8n.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    save_jsonl(per_sample_records, os.path.join(args.output_dir, "predict_relationships_n8n.jsonl"))

    print(f"Evaluation finished. Samples: {len(samples)}")
    print(f"Mean final score (mean):      {summary['mean_final_score_mean']:.4f}")
    print(f"Mean final score (harmonic):  {summary['mean_final_score_harmonic']:.4f}")
    print(f"Mean final score (geometric): {summary['mean_final_score_geometric']:.4f}")


if __name__ == "__main__":
    # Load .env from current working dir, eval folder, counseling_agents, and parent folders
    script_dir = Path(__file__).resolve().parent
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(script_dir / ".env")
    load_dotenv(script_dir.parent / ".env")
    load_dotenv(script_dir.parent.parent / ".env")
    main()
