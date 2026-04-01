import logging
logger = logging.getLogger(__name__)

class RAGManager:
    def __init__(self, vector_store, config):
        self.vector_store = vector_store
        self.top_k = config["retrieval"]["rag_top_k"]
        self.threshold = config["retrieval"].get("threshold", 1.0)

    def retrieve_docs(self, query: str):
        results = self.vector_store.similarity_search_with_score(query, k=self.top_k)
        
        filtered_docs = []
        for doc, score in results:
            if score < self.threshold:
                source = doc.metadata.get("source", "Unknown Source")
                content_preview = doc.page_content[:30].replace('\n', ' ')
                
                logger.info(f"RAG Match Found - Source: {source} | Score: {score:.2f} | Content: {content_preview}...")
                
                filtered_docs.append(doc)
        
        return filtered_docs