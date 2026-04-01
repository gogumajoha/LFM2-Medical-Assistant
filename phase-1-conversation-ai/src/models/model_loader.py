import torch
import logging
from llama_cpp import Llama
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class ModelManager:
    @staticmethod
    def load_embedding(model_name: str):
        from langchain_huggingface import HuggingFaceEmbeddings
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={'device': device})

    @staticmethod
    def load_gguf_llm(gguf_path: str, llm_config: Optional[Dict[str, Any]] = None):
        logger.info(f"Loading LFM2 GGUF via llama-cpp-python: {gguf_path}")
        
        n_ctx = llm_config.get("n_ctx", 1024) if llm_config else 1024
        n_batch = llm_config.get("n_batch", 128) if llm_config else 128
        
        llm = Llama(
            model_path=gguf_path,
            n_gpu_layers=-1,
            n_ctx=n_ctx,
            n_batch=n_batch,
            logits_all=False,
            verbose=False
        )
        return llm, None