import argparse
import requests
import json
import uuid
from prompt_toolkit import PromptSession

# Replace with your actual production webhook URL from n8n
url = "https://athena.tu.temple.edu/n8n/webhook/reverse_bot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("n8n webhook chat")
    parser.add_argument(
        "--session_id",
        type=str,
        default="",
        help="Optional existing n8n session ID to reuse.",
    )
    return parser.parse_args()


# Optional: keep TCP connection alive across messages
http = requests.Session()
session = PromptSession()


def new_session_id() -> str:
    return uuid.uuid4().hex


args = parse_args()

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

    # Data to send
    payload = {
        "chatInput": user_input,
        "sessionId": session_id,
    }

    try:
        # Send POST request
        response = http.post(url, json=payload, timeout=120)
        # Print response from n8n
        print("Status code:", response.status_code)
        response.raise_for_status()

        data = response.json()
        if isinstance(data, list) and data:
            output = data[0].get("output", "")
        elif isinstance(data, dict):
            output = data.get("output", "")
        else:
            output = ""

        print("Chatbot:", output)
    except Exception as exc:
        print(f"Request failed: {exc}")

