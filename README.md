# 📄 AI Document Intelligence Platform

Enterprise-Style Retrieval-Augmented Generation (RAG) System powered by Local LLM.

---

## 🚀 Overview

AI Document Intelligence Platform is a fully offline Retrieval-Augmented Generation (RAG) system that allows users to upload PDF documents and perform context-aware semantic search using a local LLM powered by Ollama.

This project demonstrates practical implementation of modern RAG architecture using FAISS vector indexing and local embeddings.

---

## 🧠 Architecture

PDF → Document Loader → Text Chunking → Embeddings (nomic-embed-text) → FAISS Vector Store → Retriever → Local LLM (phi3/mistral) → Response

---

## ✨ Key Features

- 🔎 Semantic Search
- 🧠 Context-Aware Q&A
- ⚙ Adjustable Chunk Size
- 📊 Configurable Retrieval Depth (Top-K)
- 💻 Fully Offline Inference
- 🔁 Model Switching (phi3 / mistral)

---

## 🛠 Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Ollama (Local LLM)
- nomic-embed-text embeddings

---

## 📦 Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/ai-document-intelligence.git
cd ai-document-intelligence
```

2. Create virtual environment:

```bash
python -m venv venv
```

3. Activate environment:

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
streamlit run app.py
```

---

## 📸 Demo

(Add screenshot here after upload)

---

## 📚 Learning Outcomes

- Practical implementation of RAG architecture
- Vector search using FAISS
- Local LLM integration with Ollama
- Performance tuning via chunk size and retrieval depth
- Building production-style AI interfaces using Streamlit

---
## 📸 Live Demo

![AI Demo](screenshots/demo.png)

## 👨‍💻 Developed As

AI/ML Portfolio Project demonstrating modern document intelligence systems using local inference.
