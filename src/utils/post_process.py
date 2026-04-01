def clean_medical_response(text: str) -> str:
    clean_text = text.strip()
    
    prefixes = ["Assistant:", "assistant:", "AI:", "Response:"]
    for prefix in prefixes:
        if clean_text.startswith(prefix):
            clean_text = clean_text[len(prefix):].strip()
    
    while "\n\n\n" in clean_text:
        clean_text = clean_text.replace("\n\n\n", "\n\n")
        
    return clean_text