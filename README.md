# AI Document Q&A Bot

A RAG (Retrieval-Augmented Generation) based chatbot that answers questions from uploaded PDF documents using LangChain, FAISS, and OpenAI API.

## Features
- Upload any PDF and ask questions from it
- Uses FAISS vector store for fast semantic search
- Context-aware answers using OpenAI GPT-3.5
- Saves vector index locally to avoid reprocessing

## Tech Stack
- **Python** — Core language
- **LangChain** — RAG pipeline orchestration
- **FAISS** — Vector store for document embeddings
- **OpenAI API** — Embeddings + GPT-3.5 for response generation
- **PyPDF** — PDF loading and parsing

## How It Works
1. PDF is loaded and split into small chunks
2. Each chunk is converted into vector embeddings using OpenAI
3. Embeddings are stored in a FAISS vector index
4. On each question, top-3 relevant chunks are retrieved
5. GPT-3.5 generates a context-aware answer from those chunks

## Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/amreen-dev-ai/ai-doc-qa-bot.git
cd ai-doc-qa-bot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your OpenAI API key
```bash
cp .env.example .env
# Open .env and add your key:
# OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Run the bot
```bash
python app.py
```

### 5. Example Usage
```
Enter the path to your PDF file: sample.pdf
Your Question: What is this document about?
Answer: This document is about...

Your Question: exit
Goodbye!
```

## Project Structure
```
ai-doc-qa-bot/
├── app.py              # Main application
├── requirements.txt    # Dependencies
├── .env.example        # API key template
├── .gitignore
└── README.md
```

## Author
Raine | [GitHub](https://github.com/amreen-dev-ai) | [LinkedIn](https://linkedin.com/in/amreen-ch)
