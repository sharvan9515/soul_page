# Conversational Knowledge Bot

This project implements a conversational AI agent capable of answering questions using:
1.  **Local Knowledge Base**: Documents ingested into a vector store.
2.  **Web Search**: Using SerpAPI/Google Search.
3.  **Wikipedia**: General knowledge.

It maintains conversation history (Memory) to allow for follow-up questions.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Environment Variables**:
    Rename `.env.example` to `.env` and configure your API keys:
    ```ini
    OPENAI_API_KEY=sk-...    # Required for Embeddings
    GROQ_API_KEY=gsk_...     # Required for LLM
    SERPAPI_API_KEY=...      # Optional, for web search
    ```

## Usage

### 1. Ingest Documents (Build Knowledge Base)
Place your text files (e.g., .txt, .md, .pdf) in a `data/` folder.
```bash
python ingest.py
```

### 2. Run the Bot

**Option A: Web Interface (Recommended)**
```bash
streamlit run app.py
```

**Option B: CLI Version**
```bash
python bot.py
```

## Tools
- **local_retriever**: Automatically used if `./vectorstore` exists.
- **web_search**: Used if `SERPAPI_API_KEY` is set.
- **wikipedia**: Always available fallback.
