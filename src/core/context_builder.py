def build_context(query, recent_mem, similar_mem, rag_docs, config):
    """
    Unified Budget-based Context Builder
    - Applies weights to each data source (Recent, Similar, RAG).
    - Performs Top-N selection based on scores (Sliding Window approach).
    """
    
    # 1. Configuration: Load weights and turn limits from config or use defaults
    budget_config = config.get("context_budget", {})
    weights = budget_config.get("weights", {
        "recent": 1.0,   
        "similar": 0.7,  
        "rag": 0.5       
    })
    max_turns = budget_config.get("max_turns", 5) # Global limit for total context chunks
    
    candidates = []

    # [Candidate Source 1] Recent Conversation (Recency Priority)
    if recent_mem:
        for i, item in enumerate(reversed(recent_mem)):
            content = item 
            score = weights["recent"] * (1.0 - (i * 0.05)) 
            candidates.append({
                "type": "Recent", 
                "content": content, 
                "score": score, 
                "index": i
            })

    # [Candidate Source 2] Similar Past Records (Semantic Similarity)
    if similar_mem:
        for i, mem in enumerate(similar_mem):
            candidates.append({
                "type": "Past Record", 
                "content": mem, 
                "score": weights["similar"], 
                "index": i
            })

    # [Candidate Source 3] RAG Guidelines (Expert Knowledge)
    if rag_docs:
        for i, doc in enumerate(rag_docs):
            source = doc.metadata.get("source", "Official Guide")
            content = f"[{source}] {doc.page_content}"
            candidates.append({
                "type": "Guideline", 
                "content": content, 
                "score": weights["rag"], 
                "index": i
            })

    # 2. Competitive Selection: Sort by score and apply global budget cutoff
    selected = sorted(candidates, key=lambda x: x["score"], reverse=True)[:max_turns]
    
    # 3. Grouping: Re-categorize selected items into sections for prompt readability
    context_parts = []
    sections = {
        "Guideline": "### [Medical Guidelines]", 
        "Past Record": "### [Past Medical Records]", 
        "Recent": "### [Recent Conversation]"
    }

    
    for sec_type, title in sections.items():
        items = [s["content"] for s in selected if s["type"] == sec_type]
        if items:
            context_parts.append(f"\n{title}")
            context_parts.extend([
                f"- {item}" if not item.startswith(("User:", "Assistant:")) else item 
                for item in items
            ])

    # 4. Final Injection: Append the current user query
    context_parts.append(f"\nUser Question: {query}")

    return "\n".join(context_parts)