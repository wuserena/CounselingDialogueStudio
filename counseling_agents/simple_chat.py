'''
Usage: python simple_chat.py --mode webhook

'''

import argparse
import csv
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

# Ensure imports and relative files work when running as a script
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = (SCRIPT_DIR / ".." / "..").resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Load .env from counseling_agents folder and repo root (if present)
load_dotenv(SCRIPT_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")

import tinytroupe
from tinytroupe.agent import TinyPerson
from tinytroupe.environment import TinyWorld, TinySocialNetwork
from tinytroupe.examples import *

# Set your API key if it's not already in the environment
import os
# Set your API key (replace with your actual key)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
os.environ['GOOGLE_API_KEY'] = GEMINI_API_KEY

DEFAULT_N8N_WEBHOOK_URL = "http://localhost:5678/webhook/counselor_robot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Simple counseling chat")
    parser.add_argument(
        "--mode",
        type=str,
        help="webhook|gemini|ollama",
    )
    parser.add_argument(
        "--n8n_webhook_url",
        type=str,
        default=os.getenv("N8N_WEBHOOK_URL", DEFAULT_N8N_WEBHOOK_URL),
        help="n8n webhook URL for webhook mode",
    )
    parser.add_argument(
        "--session_id",
        type=str,
        default="",
        help="Optional existing n8n session ID to reuse in webhook mode.",
    )
    return parser.parse_args()


class N8nActionGenerator:
    """
    Action generator that routes an agent's reply to an n8n webhook and
    returns the response as a TALK action.
    """

    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
        self.http = requests.Session()
        self._printed_raw_response = False
        self._session_id = ""

    def start_conversation(self, session_id: str = "") -> str:
        self._session_id = session_id.strip() if session_id else uuid.uuid4().hex
        if session_id:
            print(f"n8n session reused: {self._session_id}")
        else:
            print(f"n8n session started: {self._session_id}")
        return self._session_id

    def end_conversation(self) -> str:
        previous = self._session_id
        self._session_id = ""
        print(f"n8n session ended: {previous}")
        return previous

    def _ensure_session(self) -> str:
        if not self._session_id:
            return self.start_conversation()
        return self._session_id

    def _extract_latest_user_message(self, current_messages: List[Dict[str, Any]]) -> str:
        # Walk from newest to oldest and find the last user stimulus content
        for msg in reversed(current_messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", {})
            if isinstance(content, dict) and "stimuli" in content and content["stimuli"]:
                last_stimulus = content["stimuli"][-1]
                return last_stimulus.get("content", "")
            if isinstance(content, str):
                return content
        return ""

    def generate_next_actions(self, agent, current_messages: list):
        user_text = self._extract_latest_user_message(current_messages)

        if not user_text.strip():
            actions = [{"type": "DONE", "content": "", "target": ""}]
            return actions, "assistant", {"actions": actions}, []

        try:
            session_id = self._ensure_session()
            response = self.http.post(
                self.webhook_url,
                json={"chatInput": user_text, "sessionId": session_id},
                timeout=120,
            )
            response.raise_for_status()

            if not self._printed_raw_response:
                print("n8n raw response:", response.text)
                self._printed_raw_response = True

            if not response.text:
                reply = ""
            else:
                try:
                    data = response.json()
                except ValueError:
                    reply = response.text
                else:
                    if isinstance(data, list) and data:
                        reply = data[0].get("output", "")
                    elif isinstance(data, dict):
                        reply = data.get("output", "")
                    else:
                        reply = ""

        except Exception as exc:
            reply = f"(n8n error: {exc})"

        actions = [
            {"type": "TALK", "content": reply, "target": ""},
            {"type": "DONE", "content": "", "target": ""},
        ]

        # mimic the shape tinytroupe expects
        return actions, "assistant", {"actions": actions}, []


class GeminiActionGenerator:
    """
    Action generator that sends the latest user message to Gemini (OpenAI-compatible
    endpoint) with NO system prompt and returns the response as a TALK action.
    """

    def __init__(self, api_key: str, model: str, base_url: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY/GOOGLE_API_KEY is required for gemini mode.")
        if not model:
            raise ValueError("Gemini model name is required for gemini mode.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()

    def _extract_latest_user_message(self, current_messages: List[Dict[str, Any]]) -> str:
        for msg in reversed(current_messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", {})
            if isinstance(content, dict) and "stimuli" in content and content["stimuli"]:
                last_stimulus = content["stimuli"][-1]
                return last_stimulus.get("content", "")
            if isinstance(content, str):
                return content
        return ""

    def _extract_message_text(self, msg: Dict[str, Any]) -> str:
        content = msg.get("content", {})
        if isinstance(content, dict):
            if "stimuli" in content and content["stimuli"]:
                last_stimulus = content["stimuli"][-1]
                return last_stimulus.get("content", "")
            if "actions" in content and content["actions"]:
                for action in content["actions"]:
                    if isinstance(action, dict) and action.get("type") == "TALK":
                        return action.get("content", "")
            if "action" in content and isinstance(content["action"], dict):
                if content["action"].get("type") == "TALK":
                    return content["action"].get("content", "")
        if isinstance(content, str):
            return content
        return ""

    def _build_recent_messages(
        self, current_messages: List[Dict[str, Any]], max_messages: int
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        for msg in current_messages:
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            text = self._extract_message_text(msg)
            if not text.strip():
                continue
            messages.append({"role": role, "content": text})
        if len(messages) > max_messages:
            messages = messages[-max_messages:]
        return messages

    def generate_next_actions(self, agent, current_messages: list):
        user_text = self._extract_latest_user_message(current_messages)

        if not user_text.strip():
            actions = [{"type": "DONE", "content": "", "target": ""}]
            return actions, "assistant", {"actions": actions}, []

        endpoint = self.base_url
        if not endpoint.endswith("/chat/completions"):
            endpoint = endpoint + "/chat/completions"

        messages = self._build_recent_messages(current_messages, max_messages=5)
        if not messages:
            messages = [{"role": "user", "content": user_text}]

        payload = {
            "model": self.model,
            "messages": messages,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        try:
            response = self.http.post(endpoint, json=payload, headers=headers, timeout=120)
            response.raise_for_status()
            data = response.json()
            reply = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            if not isinstance(reply, str):
                reply = str(reply)
        except Exception as exc:
            reply = f"(gemini error: {exc})"

        actions = [
            {"type": "TALK", "content": reply, "target": ""},
            {"type": "DONE", "content": "", "target": ""},
        ]
        return actions, "assistant", {"actions": actions}, []


class OllamaActionGenerator:
    """
    Action generator that sends recent chat history to an Ollama server
    using /api/generate and returns the response as a TALK action.
    """

    def __init__(self, model: str, base_url: str):
        if not model:
            raise ValueError("Ollama model name is required for ollama mode.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()

    def _extract_message_text(self, msg: Dict[str, Any]) -> str:
        content = msg.get("content", {})
        if isinstance(content, dict):
            if "stimuli" in content and content["stimuli"]:
                last_stimulus = content["stimuli"][-1]
                return last_stimulus.get("content", "")
            if "actions" in content and content["actions"]:
                for action in content["actions"]:
                    if isinstance(action, dict) and action.get("type") == "TALK":
                        return action.get("content", "")
            if "action" in content and isinstance(content["action"], dict):
                if content["action"].get("type") == "TALK":
                    return content["action"].get("content", "")
        if isinstance(content, str):
            return content
        return ""

    def _build_recent_messages(
        self, current_messages: List[Dict[str, Any]], max_messages: int
    ) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        for msg in current_messages:
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            text = self._extract_message_text(msg)
            if not text.strip():
                continue
            messages.append({"role": role, "content": text})
        if len(messages) > max_messages:
            messages = messages[-max_messages:]
        return messages

    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        lines = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                lines.append(f"User: {content}")
            else:
                lines.append(f"Assistant: {content}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def generate_next_actions(self, agent, current_messages: list):
        messages = self._build_recent_messages(current_messages, max_messages=5)
        if not messages:
            actions = [{"type": "DONE", "content": "", "target": ""}]
            return actions, "assistant", {"actions": actions}, []

        endpoint = self.base_url + "/api/generate"
        prompt = self._build_prompt(messages)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = self.http.post(endpoint, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            reply = data.get("response", "")
            if not isinstance(reply, str):
                reply = str(reply)
        except Exception as exc:
            reply = f"(ollama error: {exc})"

        actions = [
            {"type": "TALK", "content": reply, "target": ""},
            {"type": "DONE", "content": "", "target": ""},
        ]
        return actions, "assistant", {"actions": actions}, []


args = parse_args()

# kelly = TinyPerson.load_specification(str(SCRIPT_DIR / ".." / "agents" / "Kelly.agent.json"))  # Kelly, a fifth grader
Bob = TinyPerson.load_specification(str(SCRIPT_DIR / ".." / "agents" / "Bob.agent.json"))  # Bob, a high school student


if args.mode == "webhook":
    if not args.n8n_webhook_url:
        raise ValueError(
            "N8N_WEBHOOK_URL is not set. Put it in your .env, environment, or pass --n8n_webhook_url."
        )
    Sklare.action_generator = N8nActionGenerator(args.n8n_webhook_url)
elif args.mode == "gemini":
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL") or os.getenv("MODEL", "gemini-2.5-flash")
    base_url = os.getenv(
        "GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    Sklare.action_generator = GeminiActionGenerator(
        api_key=api_key,
        model=model,
        base_url=base_url,
    )
elif args.mode == "ollama":
    model = os.getenv("OLLAMA_MODEL", "gemma4:e4b")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://10.106.249.184:11434")
    Sklare.action_generator = OllamaActionGenerator(
        model=model,
        base_url=base_url,
    )
else:
    Sklare = TinyPerson.load_specification(str(SCRIPT_DIR / ".." / "agents" / "Sklare.agent.json"))  # Sklare, a university counselor

world = TinyWorld("Chat Room", [Bob, Sklare])
world.make_everyone_accessible()

# Reduce noisy logs and hide internal action rendering (e.g., THINK)
logging.getLogger("tinytroupe").setLevel(logging.WARNING)
TinyWorld.communication_display = False
TinyPerson.communication_display = False

Bob.listen("Talk to Sklare about your feeling and your peer pressure.")

if isinstance(Sklare.action_generator, N8nActionGenerator):
    Sklare.action_generator.start_conversation(args.session_id)

actions_over_time = world.run(10, return_actions=True)

if isinstance(Sklare.action_generator, N8nActionGenerator):
    Sklare.action_generator.end_conversation()

# Write only TALK actions (final responses) to a CSV file
csv_path = SCRIPT_DIR / "Peer_Pressure_Bob_tinytroupe.csv"
write_header = not csv_path.exists()
with open(csv_path, "a", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow(["agent", "content"])
    for step_actions in actions_over_time:
        for agent_name, actions in step_actions.items():
            for item in actions:
                action = item.get("action", {})
                if action.get("type") == "TALK":
                    content = (action.get("content", "") or "").replace("\n", " ")
                    if content.startswith("(n8n error:"):
                        continue
                    writer.writerow([agent_name, content])
