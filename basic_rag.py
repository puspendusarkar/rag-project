"""
basic_rag.py
------------
Version 1: Basic RAG — single retrieve -> generate pass.

Pipeline:
  1. Chunk documents into overlapping text pieces
  2. Embed each chunk locally with sentence-transformers
  3. Store embeddings in a Chroma collection (embedded vector database,
     persists to disk automatically)
  4. On a query: embed it, search Chroma for top-k similar chunks,
     stuff those chunks into a prompt, call Claude once, return the answer

Run:
    python basic_rag.py
"""

from dotenv import load_dotenv
load_dotenv()

import chromadb
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

# ---------- 1. Setup ----------

embedder = SentenceTransformer("all-MiniLM-L6-v2")  # fast, good default
client = Anthropic()  # reads ANTHROPIC_API_KEY from env
MODEL = "claude-sonnet-5"

# ---------- 2. Chunking ----------

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks (by characters, simple version)."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# ---------- 3. Vector store wrapper around Chroma ----------

class VectorStore:
    """
    Thin wrapper around a Chroma collection. Chroma is an embedded
    vector database (SQLite-backed) — unlike raw FAISS, it persists to
    disk automatically and manages ID/metadata bookkeeping for you.

    Here we use an in-memory ephemeral client (chromadb.Client()) since
    this demo re-embeds its small document list on every run anyway.
    For persistence across runs, use chromadb.PersistentClient(path=...)
    instead — see ingest.py in the full Version 4 project for that
    pattern via LangChain's Chroma wrapper.
    """
    def __init__(self, embedder, collection_name="basic_rag_demo"):
        self.embedder = embedder
        self.chroma_client = chromadb.Client()  # in-memory, ephemeral
        # Fresh collection each run to avoid duplicate ID errors on re-run
        try:
            self.chroma_client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.chroma_client.create_collection(collection_name)
        self._next_id = 0

    def add(self, texts):
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        ids = [str(self._next_id + i) for i in range(len(texts))]
        self._next_id += len(texts)
        self.collection.add(ids=ids, embeddings=embeddings, documents=texts)

    def search(self, query, k=5):
        q_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)
        docs = results["documents"][0]
        # Chroma returns cosine *distance* by default when configured for it,
        # but with the default L2 space here we just report similarity as
        # 1 - normalized distance for a rough, human-readable score.
        distances = results["distances"][0]
        return [(doc, 1 - dist) for doc, dist in zip(docs, distances)]

# ---------- 4. Retrieval + Generation ----------

def rag_query(store, question, k=5, model=MODEL):
    # Retrieve relevant chunks
    results = store.search(question, k=k)
    context = "\n\n---\n\n".join([text for text, score in results])

    # Build prompt with retrieved context
    prompt = f"""Use the following context to answer the question. If the context doesn't contain the answer, say so.

Context:
{context}

Question: {question}

Answer:"""

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text, results

# ---------- 5. Example usage ----------

if __name__ == "__main__":
    documents = [
        "The Eiffel Tower is located in Paris, France, and was completed in 1889.",
        "Python is a high-level programming language created by Guido van Rossum.",
        "The Great Wall of China is over 13,000 miles long.",
        # ... add more documents here, or load real ones via loaders.py
    ]

    # Chunk and index
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc, chunk_size=200))

    store = VectorStore(embedder)
    store.add(all_chunks)

    # Query
    answer, sources = rag_query(store, "When was the Eiffel Tower built?")
    print("Answer:", answer)
    print("\nSources used:")
    for text, score in sources:
        print(f"  [{score:.3f}] {text[:100]}...")
