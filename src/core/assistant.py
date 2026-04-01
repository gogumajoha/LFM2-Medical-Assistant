import os
import time
import logging
from typing import Any

from logger import setup_logger
from models.model_loader import ModelManager
from retrieval.vector_store import build_vector_store
from retrieval.conversation_manager import ConversationManager
from retrieval.rag_manager import RAGManager
from core.context_builder import build_context
from utils.io_json import load_json, append_to_json
from utils.config_loader import load_prompt_template, load_yaml_config
from utils.post_process import clean_medical_response

class MedicalAssistant:
    """
    Main controller for the Medical AI Assistant.
    Manages initialization, memory retrieval, and the conversation loop.
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_yaml_config(config_path)
        setup_logger(self.config["logging"])
        self.logger = logging.getLogger(__name__)
        
        self.conv_data = load_json(self.config["file_paths"]["conversation"])
        self.rag_data = load_json(self.config["file_paths"]["rag_docs"])
        self.prompt_template = load_prompt_template(self.config["file_paths"]["prompt_template"])
        
        self._initialize_components()

    def _initialize_components(self):
        self.logger.info("Initializing LFM2-350M GGUF Engine...")
        start_load = time.time()

        self.embeddings = ModelManager.load_embedding(self.config["embedding_model"])
        self.llm, _ = ModelManager.load_gguf_llm(
            self.config["llm"]["model_path"], 
            self.config["llm"]
        )
        self.logger.info(f"⏱️ Model Loading Completed: {time.time() - start_load:.2f}s")

        self.conversation_store = build_vector_store(self.conv_data, self.embeddings, is_rag=False)
        self.rag_store = build_vector_store(self.rag_data, self.embeddings, is_rag=True)

        self.conversation_manager = ConversationManager(self.conversation_store, self.config)
        self.rag_manager = RAGManager(self.rag_store, self.config)
        
        print(f"🤖 LFM2 Medical Assistant Ready!")

    def generate_response(self, query: str) -> str:
        start_gen = time.time()

        recent_mem, similar_mem = self.conversation_manager.retrieve_hybrid_memory(query, self.conv_data)
        rag_results = self.rag_manager.retrieve_docs(query)
        
        context = build_context(query, recent_mem, similar_mem, rag_results, self.config)
        final_prompt = self.prompt_template.format(context=context, query=query)

        self.llm.reset()
        response: Any = self.llm(
            final_prompt,
            max_tokens=self.config["generation"]["max_tokens"],
            # stop=self.config["generation"]["stop_sequences"],
            stop=["Patient:", "User:", "Context:", "Reasoning:", "Speech:", "1.", "\n\n"],
            temperature=self.config["generation"].get("temperature", 0.0),
            top_p=self.config["generation"].get("top_p", 0.1),
            repeat_penalty=float(self.config["generation"].get("repetition_penalty", 1.2)),
            stream=False
        )
        
        raw_answer = response['choices'][0]['text'].strip()
        self.logger.info(f"Inference Latency: {time.time() - start_gen:.2f}s")

        return clean_medical_response(raw_answer)

    def save_memory(self, query: str, answer: str):
        search_res = self.conversation_manager.vector_store.similarity_search_with_score(query, k=1)
        top_score = search_res[0][1] if search_res else 1.0

        if top_score > self.config["post_processing"].get("doc_save_threshold", 0.1):
            self.conversation_manager.vector_store.add_texts([f"User: {query} Assistant: {answer}"])
            
            new_entry = [
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer}
            ]
            self.conv_data.extend(new_entry)
            append_to_json(self.config["file_paths"]["conversation"], new_entry)
            
            self.logger.info("New conversation pair saved to JSON.")

    def run(self):
        while True:
            print(f"\n{'-'*50}")
            try:
                raw_input = input("\nUser: ")
                if raw_input.lower() in ["exit", "quit"]: 
                    print("Goodbye!")
                    break
                
                query = str(raw_input).strip()
                if not query: continue

                answer = self.generate_response(query)
                print(f"\n[LLM Response]:\n{answer}")

                self.save_memory(query, answer)

            except KeyboardInterrupt:
                print("\nShutdown...")
                break
            except Exception as e:
                self.logger.error(f"Critical Loop Error: {e}", exc_info=True)