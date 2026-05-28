from torch.utils.data import Dataset
from datasets import load_dataset
import random
import json
import csv

system_prompt = '''You are a helpful, warm, and empathetic counseling AI assistant.'''

user_prompt = '''Question: {query}

Respond with your analysis and response.'''

def load_jsonl(data_path: str):
    with open(data_path, 'r') as f:
        data = [json.loads(line) for line in f]
    return data

def load_csv_dialogue(data_path: str):
    with open(data_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)

class EmpathyDataset(Dataset):
    def __init__(self, data_path: str = None, num_samples: int = None, use_huggingface: bool = False):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to local JSONL file (for custom format)
            num_samples: Number of samples to use (None for all)
            use_huggingface: If True, load from HuggingFace counsel-chat dataset
        """
        self.data = []
        
        if use_huggingface:
            # Load from HuggingFace counsel-chat dataset
            dataset = load_dataset("nbertagnolli/counsel-chat")
            
            # Use train split
            for item in dataset['train']:
                # Extract the question text from the dataset
                question_text = item.get('questionText', '')
                question_title = item.get('questionTitle', '')
                topic = item.get('topic', 'general')
                answer_text = item.get('answerText', '')  # Real counselor response
                
                if question_text:
                    self.data.append({
                        "query": question_text,
                        "persona": f"A person seeking help with {topic}",
                        "scenario": f"Question: {question_title}" if question_title else "Mental health counseling context",
                        "reference_answer": answer_text,  # Store the real counselor's answer
                    })
        else:
            # Load from local JSONL file (original format)
            if data_path:
                if data_path.lower().endswith(".csv"):
                    rows = load_csv_dialogue(data_path)
                    pending_query = None
                    pending_persona = None
                    for row in rows:
                        agent = (row.get("agent") or "").strip()
                        content = (row.get("content") or "").strip()
                        if not agent or not content:
                            continue
                        if agent.lower() != "sklare":
                            pending_query = content
                            pending_persona = agent
                        elif agent.lower() == "sklare":
                            if pending_query:
                                self.data.append({
                                    "persona": pending_persona or "User",
                                    "scenario": "Counseling conversation",
                                    "query": pending_query,
                                    "reference_answer": content,
                                })
                                pending_query = None
                                pending_persona = None
                else:
                    anchor_data = load_jsonl(data_path)
                    for item in anchor_data:
                        self.data.append({
                            "persona": item['persona']['identity'],
                            "scenario": item['scenario'],
                            "query": item['dialogue'][0],
                            "reference_answer": item.get('reference_answer', ''),  # Optional reference
                        })
        
        # Sample if requested
        if num_samples and num_samples < len(self.data):
            self.data = random.sample(self.data, num_samples)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        prompt = [{"role": "system", "content": system_prompt}]
        prompt.append({"role": "user", "content": user_prompt.format(
            query=item["query"],
        )})
        item['prompt'] = prompt
        return item

    def shuffle(self):
        random.shuffle(self.data)
