import logging

logger = logging.getLogger(__name__)

class ConversationManager:
    def __init__(self, vector_store, config):
        self.vector_store = vector_store
        
        self.top_k = config["retrieval"].get("conversation_top_k", 3)
        self.threshold = config["retrieval"].get("threshold", 1.0)
        self.fixed_recency_count = config["retrieval"].get("fixed_recency_count", 5)

    def retrieve_hybrid_memory(self, query: str, all_texts: list):
        """
        Returns combined Recent Conversation (Recency) and Similar Conversation (Similarity)
        """
        # 1. Extract Recent Conversation
        recent_count = self.fixed_recency_count * 2
        recent_memories = all_texts[-recent_count:]

        # Enhance query with context
        search_query = query
        if recent_memories:
            search_query = f"{recent_memories[-1]} {query}"
        
        recent_strings = []

        # Group recent memories into pairs (User + Assistant)
        for i in range(0, len(recent_memories) - 1, 2):
            msg1 = recent_memories[i]
            msg2 = recent_memories[i+1]
            
            content1 = msg1['content'] if isinstance(msg1, dict) else str(msg1)
            content2 = msg2['content'] if isinstance(msg2, dict) else str(msg2)
            
            combined = f"User: {content1} Assistant: {content2}"
            recent_strings.append(combined)

        # Handle leftover message
        if len(recent_memories) % 2 != 0:
            last_msg = recent_memories[-1]
            content = last_msg['content'] if isinstance(last_msg, dict) else str(last_msg)
            role = last_msg['role'].capitalize() if isinstance(last_msg, dict) else "Unknown"
            recent_strings.append(f"{role}: {content}")
        recent_set = set(recent_strings)

        # 2. Similarity-based Search
        results = self.vector_store.similarity_search_with_score(search_query, k=self.top_k)
        similar_memories = []
        
        # Filter Results
        for doc, score in results:
            if score < self.threshold:
                if doc.page_content not in recent_set:
                    similar_memories.append(doc.page_content)

        return recent_strings, similar_memories