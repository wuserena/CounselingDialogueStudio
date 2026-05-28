from __future__ import annotations

import argparse
import csv
import json
import uuid
from pathlib import Path

import requests
from datasets import load_dataset
from prompt_toolkit import PromptSession


DEFAULT_WEBHOOK_URL = "http://localhost:5678/webhook/multi-agent"
DEFAULT_DATASET_NAME = "nbertagnolli/counsel-chat"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("n8n webhook chat / dataset runner")
    parser.add_argument(
        "--webhook_url",
        type=str,
        default=DEFAULT_WEBHOOK_URL,
        help="n8n webhook URL.",
    )
    parser.add_argument(
        "--session_id",
        type=str,
        default="",
        help="Optional existing n8n session ID to reuse.",
    )
    parser.add_argument(
        "--input_key",
        type=str,
        default="chatInput",
        help="JSON key used for the user request in the webhook payload.",
    )
    parser.add_argument(
        "--session_key",
        type=str,
        default="sessionId",
        help="JSON key used for the session id in the webhook payload.",
    )
    parser.add_argument(
        "--timeout_sec",
        type=int,
        default=120,
        help="Timeout for each webhook request.",
    )
    parser.add_argument(
        "--dataset_mode",
        action="store_true",
        default=False,
        help="Run the Hugging Face dataset through the webhook instead of interactive chat.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=DEFAULT_DATASET_NAME,
        help="Hugging Face dataset name to load in dataset mode.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use in dataset mode.",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default="",
        help="Optional topic filter for dataset mode, for example: relationship",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of dataset rows to send.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="",
        help="Output CSV path for dataset mode. Required in dataset mode.",
    )
    parser.add_argument(
        "--user_name",
        type=str,
        default="Bob",
        help="Agent name for the dataset question rows in exported CSV.",
    )
    parser.add_argument(
        "--assistant_name",
        type=str,
        default="Sklare",
        help="Agent name for the n8n response rows in exported CSV.",
    )
    parser.add_argument(
        "--include_title_prefix",
        action="store_true",
        default=False,
        help="Prefix questionText with questionTitle when available.",
    )
    parser.add_argument(
        "--new_session_per_sample",
        action="store_true",
        default=False,
        help="Start a fresh session id for each dataset row.",
    )
    return parser.parse_args()


def new_session_id() -> str:
    return uuid.uuid4().hex


def extract_n8n_output(data) -> str:
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            output = first.get("output")
            return output if isinstance(output, str) else json.dumps(first, ensure_ascii=False)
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


def send_to_n8n(
    http: requests.Session,
    webhook_url: str,
    input_key: str,
    session_key: str,
    timeout_sec: int,
    session_id: str,
    user_input: str,
) -> str:
    payload = {
        input_key: user_input,
        session_key: session_id,
    }
    response = http.post(webhook_url, json=payload, timeout=timeout_sec)
    response.raise_for_status()
    return extract_n8n_output(response.json())


def build_user_message(item: dict, include_title_prefix: bool) -> str:
    question_text = (item.get("questionText") or "").strip()
    question_title = (item.get("questionTitle") or "").strip()
    if include_title_prefix and question_title:
        return f"{questionTitle_to_label(question_title)}\n\n{question_text}".strip()
    return question_text


def questionTitle_to_label(question_title: str) -> str:
    return question_title.strip()


def run_interactive(args: argparse.Namespace) -> None:
    http = requests.Session()
    session = PromptSession()

    session_id = args.session_id.strip() if args.session_id else new_session_id()
    if args.session_id:
        print(f"Reusing conversation session: {session_id}")
    else:
        print(f"Started conversation session: {session_id}")
    print("Type /new to start a new conversation session, /exit to quit.")

    while True:
        user_input = session.prompt("User: ")

        if user_input.strip().lower() == "/exit":
            break

        if user_input.strip().lower() == "/new":
            session_id = new_session_id()
            print(f"Started new conversation session: {session_id}")
            continue

        if not user_input.strip():
            continue

        try:
            output = send_to_n8n(
                http=http,
                webhook_url=args.webhook_url,
                input_key=args.input_key,
                session_key=args.session_key,
                timeout_sec=args.timeout_sec,
                session_id=session_id,
                user_input=user_input,
            )
            print("Chatbot:", output)
        except Exception as exc:
            print(f"Request failed: {exc}")


def run_dataset_mode(args: argparse.Namespace) -> None:
    if not args.output_csv:
        raise ValueError("--output_csv is required when --dataset_mode is used.")

    http = requests.Session()
    dataset = load_dataset(args.dataset_name)
    if args.split not in dataset:
        raise KeyError(f"Split '{args.split}' not found. Available: {list(dataset.keys())}")

    rows = list(dataset[args.split])
    if args.topic.strip():
        requested_topic = args.topic.strip().lower()
        rows = [
            item for item in rows
            if (item.get("topic") or "").strip().lower() == requested_topic
        ]
    if args.limit is not None:
        rows = rows[: args.limit]

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    session_id = args.session_id.strip() if args.session_id else new_session_id()
    print(f"Dataset mode started. Rows to process: {len(rows)}")
    if args.topic.strip():
        print(f"Topic filter: {args.topic.strip()}")
    print(f"Initial session id: {session_id}")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["agent", "content"])

        for idx, item in enumerate(rows, start=1):
            if args.new_session_per_sample:
                session_id = new_session_id()

            user_message = build_user_message(item, args.include_title_prefix)
            if not user_message:
                print(f"[WARN] Skipping empty questionText at row {idx}")
                continue

            try:
                assistant_message = send_to_n8n(
                    http=http,
                    webhook_url=args.webhook_url,
                    input_key=args.input_key,
                    session_key=args.session_key,
                    timeout_sec=args.timeout_sec,
                    session_id=session_id,
                    user_input=user_message,
                )
            except Exception as exc:
                print(f"[WARN] Request failed at row {idx}: {exc}")
                assistant_message = ""

            writer.writerow([args.user_name, user_message])
            writer.writerow([args.assistant_name, assistant_message])

            if idx % 10 == 0 or idx == len(rows):
                print(f"Processed {idx}/{len(rows)}")

    print(f"Saved dataset request/response pairs to {output_path}")


def main() -> None:
    args = parse_args()
    if args.dataset_mode:
        run_dataset_mode(args)
    else:
        run_interactive(args)


if __name__ == "__main__":
    main()
