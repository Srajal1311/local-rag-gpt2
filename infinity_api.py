from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import numpy as np

app = FastAPI()

MODEL_NAME = "all-mpnet-base-v2"   # 768-dim
try:
    model = SentenceTransformer(MODEL_NAME, device="cpu")
except Exception as e:
    raise RuntimeError(f"Failed to load {MODEL_NAME}: {e}")

# Warmup to avoid first-call latency
_ = model.encode(["warmup"], convert_to_numpy=True)

class EmbedRequest(BaseModel):
    texts: List[str]
    normalize: Optional[bool] = False  # <— matches the client code

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "dim": 768}

@app.post("/embed")
def embed_texts(request: EmbedRequest):
    texts = request.texts
    if not texts or not isinstance(texts, list):
        raise HTTPException(status_code=400, detail="Invalid input: Provide a non-empty list of texts.")

    try:
        embeddings = model.encode(texts, convert_to_numpy=True,batch_size=32,show_progress_bar=False)
        if request.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
            embeddings = embeddings / norms
        return {"embeddings": embeddings.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
