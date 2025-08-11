Local RAG — PDFs → Local Embeddings → Pinecone → Local GPT-2
A simple, fully local RAG pipeline (except Pinecone) that:

1. loads PDFs from documents/
2. chunks them
3. gets embeddings from a local FastAPI server (all-mpnet-base-v2)
4. stores/searches vectors in Pinecone
5. answers questions with a local Hugging Face model (GPT-2) wrapped for LangChain

PDFs ──chunk→ text chunks ──embed (local)→ vectors ──► Pinecone
                                              ▲                │
                                              │                ▼
                                      query ──┴── retrieve top-k ── context → GPT-2 → answer
                                      
Features :-

1. Local embedding server (FastAPI + sentence-transformers)
2. Vector DB: Pinecone (serverless)
3. Local LLM: GPT-2 via transformers (no OpenAI calls)
4. Works on Windows/PowerShell
5. Token-aware tips to avoid GPT-2’s 1k token context limit


Repo structure (suggested)

.
├─ infinity_api.py            # FastAPI embedding server
├─ requirements.txt
├─ .env.example               # sample env (no secrets)
├─ notebooks/
│  └─ local_rag.ipynb         # your notebook (clear outputs before commit)
├─ documents/
│  └─ .gitkeep                # keep folder in git; real PDFs stay local
├─ models/                    # (ignored) local HF models if you download any
├─ README.md
└─ .gitignore

Prerequisites:-

1. Python 3.10+ (3.11 recommended)

2. A Pinecone account (Serverless project, API key)

3. Windows PowerShell (commands below use PS)
