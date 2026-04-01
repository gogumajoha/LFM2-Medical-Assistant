# 🤖 LFM2 Medical Assistant

This project is an AI Medical Assistant that combines a Small Language Model (**LFM2-350M**) with **RAG (Retrieval-Augmented Generation)** technology to provide personalized consultations based on user medical history and symptoms.

By structuring all data, configurations, and prompts in **JSON and YAML** formats, we have achieved "**Zero HardCoding**," ensuring consistency and scalability of the data pipeline.

---

## 🌟 Key Features

*   **LFM2-350M GGUF Based**: Utilizes a lightweight model to provide fast and efficient inference even in local GPU environments (CUDA).
*   **Zero HardCoding**: All configuration values such as model paths, thresholds, and file locations are centrally managed in `config/config.yaml`.
*   **JSON Native Architecture**: Maximizes data compatibility by managing conversation history, medical knowledge (RAG), and prompt templates entirely in JSON.
*   **Hybrid Memory Retrieval**:
    *   **Recency**: Captures the flow of recent conversations (Short-term Memory).
    *   **Similarity**: Retrieves important records from past conversations that are similar to the current query (Long-term Memory).
*   **Defensive Context Building**: Automatically summarizes and truncates content based on importance to ensure the input token limit (Context Window) is not exceeded.
*   **Budget-based Context Construction**: Dynamically selects the most valuable context (Recent, Similar, RAG) based on configurable weights and a global turn limit.
*   **Optimized Architecture**: Features a modular class-based design with efficient memory management (Zero Redundant I/O).

---

## 📂 Project Structure

```text
conversation-ai/
├── config/
│   └── config.yaml          # [Core] Central system configuration (model paths, search params, logging)
├── data/
│   ├── sample_conversation.json  # Conversation history database
│   └── sample_rag_docs.json      # RAG medical knowledge base
├── prompts/
│   └── medical_robot.json   # JSON structured system prompt & persona settings
├── src/
│   ├── core/
│   │   ├── assistant.py       # [New] MedicalAssistant logic
│   │   └── context_builder.py # [Moved] Context construction logic
│   ├── models/
│   │   ├── LFM2-350M-Q4_K_M.gguf
│   │   └── model_loader.py
│   ├── retrieval/
│   │   ├── conversation_manager.py
│   │   ├── rag_manager.py
│   │   └── vector_store.py
│   ├── utils/
│   │   ├── config_loader.py
│   │   ├── io_json.py
│   │   └── post_process.py
│   ├── logger.py
│   ├── main.py               # Entry point (Simple execution loop)
│   └── verify_logger.py
├── test_case/                # Test scenarios for system verification
│   ├── case1.txt             # Allergy/Rhinitis check
│   ├── case2.txt             # Hypertension/Caffine check
│   └── case3.txt             # Diabetes/Hypoglycemia check
├── logs/                     # Runtime log storage
├── logs_test/                # Test log storage
├── requirements.txt          # Python dependency list
├── setup.txt                 # Detailed installation guide
└── README.md                 # Project documentation
```

---

## 🛠️ Installation

This project is optimized for **Python 3.9+** and **NVIDIA GPU (CUDA 11.8 or higher)** environments.

### 1. Create and Activate Virtual Environment
```bash
conda create -n conversation-ai python=3.9
conda activate conversation-ai
```

### 2. Install Basic Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### 3. Install Core Libraries for GPU Acceleration
`llama-cpp-python` and `torch` must be installed specifically for your PC's CUDA version to ensure performance.

**Install PyTorch (for CUDA 11.8):**
```bash
pip install torch>=2.0.0 --extra-index-url https://download.pytorch.org/whl/cu118
```

**Install Llama-cpp-python (Enable CUDA Acceleration):**
> ⚠️ Installation may take 5-10 minutes. Do not cancel the process.
```bash
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

---

## ⚙️ Configuration Guide

All system parameters can be modified in the `config/config.yaml` file. You do not need to modify the code directly.

Below is a detailed explanation of each parameter.

```yaml
# config/config.yaml

embedding_model: "sentence-transformers/all-MiniLM-L6-v2" # The HuggingFace model ID used for generating embeddings.

llm:
  model_id: "LiquidAI/LFM2-350M-GGUF"        # Identifier for the LLM model.
  model_path: "src/models/LFM2-350M-Q4_K_M.gguf" # Relative path to the GGUF model file.
  n_ctx: 2048       # Maximum context window size (in tokens) the model can handle.
  n_ctx: 2048       # Maximum context window size (in tokens) the model can handle.
  n_batch: 128      # Number of prompt tokens to process in parallel (batch size).

context_budget:
  max_turns: 5      # Maximum number of context items (chunks) to include in the final prompt.
  weights:
    recent: 1.0     # Priority weight for recent conversations.
    similar: 0.8    # Priority weight for similar past conversations.
    rag: 0.6        # Priority weight for RAG knowledge.

retrieval:
  recency_window: 30        # Number of recent characters/tokens to consider for initial context (approximate).
  conversation_top_k: 5     # Number of similar past conversation pairs to retrieve (Long-term Memory).
  rag_top_k: 5              # Number of relevant medical documents to retrieve from RAG (Knowledge).
  threshold: 1.0            # Similarity distance threshold (lower is stricter for Euclidean/L2).
  fixed_recency_count: 3    # Number of most recent conversation pairs to always include (Short-term Memory).

generation:
  max_tokens: 64            # Maximum number of tokens the model generates per response.
  repetition_penalty: 1.3   # Penalty score to prevent the model from repeating the same text.
  stop_sequences: ["User:", "###", "Context:"] # Strings that trigger the model to stop generating.
  temperature: 0.0          # Rndomness in generation
  top_p: 0.1                # Nucleus sampling

file_paths:
  conversation: "data/sample_conversation.json" # Path to the JSON file storing conversation history.
  rag_docs: "data/sample_rag_docs.json"         # Path to the JSON file containing medical reference documents.
  prompt_template: "prompts/medical_robot.json" # Path to the JSON file defining the prompt structure.

post_processing:
  max_sentences: 3          # Maximum number of sentences to keep in the final response (truncation).
  min_sentence_length: 2    # Minimum length of a sentence to be considered valid.
  doc_save_threshold: 0.1   # Similarity score threshold to decide whether to save new user input to the DB.
  similarity_top_k: 1       # Number of similar docs to check against before saving (deduplication check).

logging:
  level: "INFO"             # Logging level (DEBUG, INFO, WARNING, ERROR).
  log_dir: "logs"           # Directory where log files are stored.
  filename: "app.log"       # Name of the log file.
  max_bytes: 10485760       # Maximum size of a log file before rotation (10MB).
  backup_count: 5           # Number of backup log files to keep.
  format: "%(asctime)s | %(name)s | %(levelname)s | %(message)s" # Log message format.
  date_format: "%Y-%m-%d %H:%M:%S" # Date format in logs.
```

---

## 🚀 Usage

### 1. System Verification
Verify if the installation was successful and the logging system is working correctly.
```bash
python src/verify_logger.py
```

### 2. Run Main Assistant
Start the interactive interface.
```bash
python src/main.py
```
-   Type `exit` or `quit` to terminate the session.

### 3. Testing Guide
We provide pre-defined test cases to verify the hybrid retrieval logic. Refer to `test_case/` for detailed scenarios.

1.  **Read Scenario**: Open a test case file (e.g., `test_case/case1.txt`).
2.  **Input Commands**: Enter the user commands step-by-step into the running assistant.
3.  **Verify Output**: Check if the assistant's response matches the "Expected Result".


---

## 📊 Mechanism

### Architecture Flowchart

```mermaid
graph TD
    %% User Input
    User["User Input"] --> Query{Query Processing}

    %% Retrieval Layer
    subgraph Retrieval_System ["Hybrid Retrieval System"]
        Query --> RAG["RAG Manager (Medical Knowledge)"]
        Query --> Memory["Conversation Manager (History)"]
        
        Memory --> Recency["Recent Dialogues"]
        Memory --> Similarity["Similar Past Dialogues"]
    end

    %% Context Building
    RAG --> Builder["Context Builder"]
    Recency --> Builder
    Similarity --> Builder
    Builder --> Prompt["Final Prompt Construction"]

    %% Configuration
    Config["config.yaml"] -.-> Retrieval_System
    Config -.-> LLM

    %% Inference Layer
    Prompt --> LLM["LFM2-350M GGUF Engine"]
    LLM --> Response["Generate Response"]

    %% Feedback Loop
    Response --> User
    Response --> Save["Update JSON/Vector DB"]
```

### Detailed Logic
1.  **Hybrid Retrieval**: When a user asks a question, `conversation_manager.py` fetches the most recent conversation history (Recency) and searches for similar past conversations (Similarity). Simultaneously, `rag_manager.py` retrieves relevant medical knowledge.
2.  **Context Construction**: `context_builder.py` assembles the gathered information using a **Budget-based Weighted System**.
    *   **Weighting**: Assigns scores to data sources (Recent > Similar > RAG) based on `config.yaml`.
    *   **Unified Competition**: All candidates (Recent, Similar, RAG) compete in a single pool sorted by score.
    *   **Budgeting**: Selects the top-N items up to the `max_turns` limit, ensuring the most valuable context is preserved regardless of source.
    *   **Formatting**: Groups selected items by category for cleaner LLM ingestion.
3.  **Inference**: The constructed prompt is sent to the LFM2 model using parameters defined in `config.yaml` (e.g., `temperature`, `top_p`) to generate a response.
4.  **Feedback Loop**: If the generated response is deemed valid (passes the threshold), it is automatically saved to the conversation history database (`conversation.json`), serving as knowledge for future interactions.
