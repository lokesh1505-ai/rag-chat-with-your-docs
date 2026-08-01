# Chat With Your Documents (RAG App)

Upload PDFs and ask questions about them in natural language. Uses
Retrieval-Augmented Generation (RAG): your question is matched against
relevant chunks of your documents using AI embeddings, and those chunks
are given to Google's Gemini model to generate a grounded answer.

## Setup

```bash
pip install -r requirements.txt
```

## Get a free Gemini API key

1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Sign in with a Google account
3. Click "Get API key" → "Create API key"
4. Copy the key (you'll paste it into the app's sidebar, not into any file)

## Run

```bash
streamlit run app.py
```

1. Paste your Gemini API key into the sidebar
2. Upload one or more PDFs
3. Click "Process Documents"
4. Ask questions in the chat box at the bottom

## How it works

- `utils/pdf_processor.py` — extracts text from PDFs and splits it into
  overlapping chunks (so context isn't lost at chunk boundaries)
- `utils/vector_store.py` — converts chunks into embeddings using
  `sentence-transformers` and stores them in a FAISS index for fast
  similarity search
- `utils/gemini_client.py` — takes the most relevant chunks for a question
  and asks Gemini to answer using only that context
- `app.py` — Streamlit chat interface tying it all together

## Security note

Your API key is entered at runtime in the sidebar and is never saved to
a file or uploaded anywhere. If you push this project to GitHub, the key
will NOT be included — just don't hardcode it into any `.py` file.

## Ideas to extend this project

- Support DOCX and TXT uploads, not just PDF
- Show page numbers alongside sources
- Add a "clear chat" button
- Persist the vector index so you don't have to reprocess PDFs every session
- Swap Gemini for a local model (via Ollama) for a fully offline version
