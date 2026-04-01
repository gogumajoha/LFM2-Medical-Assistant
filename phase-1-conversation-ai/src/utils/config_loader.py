import json
import os
import yaml

def load_prompt_template(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt template not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    rules = data.get("rules", {})
    if isinstance(rules, dict):
        rules_text = "\n".join([f"{k.split('_', 1)[1].capitalize() if '_' in k else k}: {v}" for k, v in rules.items()])
    else:
        rules_text = str(rules)
    
    return f"{data.get('instruction', '')}\n\n[Rules]\n{rules_text}\n\n{data.get('input_template', '')}"

def load_yaml_config(path: str) -> dict:
    """Helper to load config.yaml centrally"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)