import json
import os
from typing import Any, List

def load_json(path: str) -> List[Any]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return []

def save_json(path: str, data: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def append_to_json(path: str, new_items: List[Any]):
    data = load_json(path)
    if isinstance(data, list):
        data.extend(new_items)
        save_json(path, data)
    else:
        save_json(path, new_items)