import torch
import logging
from langchain_community.vectorstores.faiss import FAISS
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# Load embedding model using GPU
def load_gpu_embedding_model(model_name: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Embedding Model Device: {device}")

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )

# Build vector store
def build_vector_store(json_data, embeddings, is_rag=True):
    if not json_data:
        return FAISS.from_texts(["Initial setup"], embeddings)

    texts = []
    metadatas = []

    if is_rag:
        # For RAG: Separate id, source, and content
        for item in json_data:
            content = item.get("content", "")
            if content:
                texts.append(content)
                metadatas.append({
                    "id": item.get("id"),
                    "source": item.get("source", "Unknown")
                })
    else:
        for i in range(0, len(json_data) - 1, 2):
            user_msg = json_data[i].get("content", "")
            assist_msg = json_data[i+1].get("content", "")
            combined = f"User: {user_msg} Assistant: {assist_msg}"
            texts.append(combined)
            metadatas.append({"type": "conversation_pair"})
        
        # Process last message
        if len(json_data) % 2 != 0:
            texts.append(json_data[-1].get("content", ""))
            metadatas.append({"type": "single_message"})

    # Save to FAISS
    return FAISS.from_texts(texts, embeddings, metadatas=metadatas)

# Retrieval function
def retrieve_similar(store, query, top_k):
    return store.similarity_search(query, k=top_k)