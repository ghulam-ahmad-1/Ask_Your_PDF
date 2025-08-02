# 📄 AskYourPDF

AskYourPDF is a Streamlit-based application that allows users to **upload PDF documents** and **interactively query them using natural language**. It combines the power of **Google Gemini 1.5 Flash**, **Chroma Vector DB**, and **Sentence Transformers** to deliver fast and context-aware answers.

---

## 🔍 Features

- Upload and view PDF documents in-browser  
- Automatically extract, split, and embed document content  
- Store embeddings in **ChromaDB** for efficient semantic search  
- Use **Gemini 1.5 Flash** to generate precise, context-driven answers  
- Summarize entire documents with one query  
- Minimal, responsive Streamlit UI

---

## 🚀 Tech Stack

- `Streamlit` – Frontend UI  
- `Google Generative AI (Gemini)` – Language understanding and response generation  
- `ChromaDB` – Lightweight vector store for retrieval  
- `SentenceTransformers` – Embedding generation (`all-MiniLM-L6-v2`)  
- `PyPDF2` – PDF content extraction

---

## 🛠️ Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/askyourpdf.git
   cd askyourpdf
