# 📝 Project Report: Conversation History & Context Management

**Subject:** Report on Dynamic Memory Retrieval and Context Optimization for LFM2 Medical Assistant

## 1. Executive Summary

The "Conversation History" section of this project aims to build an intelligent memory system within a Small Language Model (SLM, 350M parameters) environment. This system is designed to **accurately recall a user's medical history and maintain dialogue continuity.** By implementing **'Hybrid Memory Retrieval'** technology and utilizing **quantized GGUF models**, we have ensured high-speed, reliable medical consultation services on local hardware.

## 2. Key Implementations (What I've Done)

### 2.1 Hybrid Memory System (Recency + Relevance)

Instead of a simple sequential log, I developed a dual-layered memory management system:

* **Recency (Maintaining Flow)**: Fixed 3 to 5 of the most recent turns using a sliding window approach to preserve the conversational context.
* **Semantic Similarity (Semantic Search)**: Leveraged **FAISS Vector Store** to retrieve relevant **past diagnoses and prescription information** (e.g., Amlodipine, Metformin) in real-time based on query similarity.

### 2.2 Weighted Context Builder (Budget Management)

Designed an algorithm to prioritize information injected into the prompt:

* **Weighted Selection**: Assigned weights—Recent Chat (1.0), Similar Past Records (0.7), and RAG Guidelines (0.5)—to select only the highest-scoring information.
* **Token Budgeting**: Optimized the information mix within the model's token budget to prevent performance degradation caused by information overload.

### 2.3 Persistent Memory

* Implemented real-time serialization of all dialogue pairs into local JSON files.
* Configured the system to automatically rebuild the Vector Store upon restart, ensuring the preservation of a user’s **Long-term Medical History**.

## 3. Technical Challenges & Solutions (Problem Solved)

### 3.1 Optimization for SLM (LFM2-350M)

* **Resolving Instruction Overload**: Discovered that excessive rules degraded response quality; solved this by introducing **Zero-rule Prompting** to minimize instructions and maximize the model's inherent reasoning capability.
* **Eliminating Hallucinated Labels**: Successfully blocked the generation of unnecessary labels (e.g., `Reasoning:`, `Patient:`) using **Hard Stop Sequences** and post-processing logic.

### 3.2 Ensuring Data Integrity and Consistency

* Simplified section delimiters within the context and fine-tuned parameters such as **Repetition Penalty (1.3)** and **Temperature (0.0)** to ensure consistent and reliable responses.

### 3.3 Hardware-Level Optimization via GGUF

* **Efficient Deployment**: Adopted the **GGUF format** to enable high-performance inference even in environments with limited VRAM.
* **4-bit Quantization**: Utilized **Q4_K_M quantization** to significantly reduce model size while maintaining reasoning accuracy, resulting in an average **Inference Latency of under 0.6 seconds**.

## 4. Future Plans

### 4.1 Expansion of Domain-Specific RAG Datasets

* I plan to systematically build a database of professional medical guidelines for **Home-care Robots**, enabling responses that go beyond simple conversation to provide professional-grade medical advice.

### 4.2 Persona Enhancement via Fine-tuning

* I intend to perform **Fine-tuning** using datasets optimized for medical assistants to define a clear persona, ensuring **consistent response tones** across all interaction scenarios.