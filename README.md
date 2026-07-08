# 📄 Document Q&A Assistant (RAG + Claude)

An AI-powered web application that lets you **upload any PDF document and ask questions about it in natural language** — in English or Arabic. Built with Retrieval-Augmented Generation (RAG) to deliver accurate, source-grounded answers without hallucination.

---

## 🎯 Problem

Extracting specific information from long documents — contracts, financial reports, resumes, official letters — is slow and manual. You open the file and search with your eyes. This tool lets you simply **ask a question** and get an accurate answer drawn directly from the document.

Unlike pasting text into a general chatbot, this system:
- Handles documents too large to fit in one prompt
- Answers **only** from the actual document (no hallucination)
- Works on any PDF you upload, in multiple languages

---

## 🧠 How It Works — RAG Pipeline

Retrieval-Augmented Generation combines document search with an LLM:

1. **Load** — extract text from the uploaded PDF
2. **Clean** — filter noise (e.g. reversed non-Latin header text)
3. **Chunk** — split text into overlapping segments (500 chars, 100 overlap)
4. **Embed** — convert each chunk into a vector capturing its meaning
5. **Store** — index vectors in a Chroma vector database
6. **Retrieve** — semantic search finds the chunks most relevant to the question
7. **Generate** — Claude answers using only the retrieved context

The LLM is instructed to answer strictly from the retrieved chunks, and to say when the answer isn't in the document — preventing hallucination.

---

## ✨ Features

- **Upload any PDF** through a clean web interface
- **Ask questions in natural language** (English or Arabic)
- **Source transparency** — view the exact chunks used for each answer
- **No hallucination** — answers grounded in the document only
- **Fast** — vector database cached after first load

---

## 🛠️ Tech Stack

Python · Streamlit · LangChain · ChromaDB · Sentence-Transformers (embeddings) · Anthropic Claude API · PyPDF

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your Anthropic API key to a .env file
echo "ANTHROPIC_API_KEY=your_key_here" > .env

# 3. Launch the app
streamlit run streamlit_app.py
```

The app opens in your browser at `localhost:8501`. Upload a PDF and start asking questions.

---

## 🗂️ Project Structure

```
rag-document-assistant/
├── README.md
├── requirements.txt
├── streamlit_app.py      # the web application
├── app.py                # command-line version (for reference)
└── .env                  # API key (not committed)
```

---

## 💡 Key Design Decisions

- **Semantic search over keyword matching** — retrieves chunks by *meaning*, so a question about "coverage" finds relevant text even without exact word matches.
- **Source-grounded prompting** — the LLM is constrained to the retrieved context, making answers verifiable and trustworthy.
- **Free local embeddings** — uses an open-source embedding model, keeping costs to only the LLM calls.

---

## 📈 Possible Extensions

- Support multiple documents at once
- Add conversation memory for follow-up questions
- Deploy to the cloud (Streamlit Community Cloud) for a public demo
- Add support for Word/Excel files beyond PDF
