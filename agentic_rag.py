"""
agentic_rag.py
---------------
Version 2: Agentic RAG using the raw Anthropic SDK's tool-use feature.

Unlike basic_rag.py, the LLM here decides FOR ITSELF whether/when/how
many times to retrieve, by being given a `retrieve` tool. This handles
multi-hop questions (e.g. "compare X and Y") much better than a single
fixed retrieval pass.

Run:
    python agentic_rag.py
"""

from dotenv import load_dotenv
load_dotenv()

import chromadb
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic

# ---------- 1. Setup ----------

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = Anthropic()
MODEL = "claude-sonnet-5"

# ---------- 2. Chunking ----------

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# ---------- 3. Vector store wrapper around Chroma ----------

class VectorStore:
    """See basic_rag.py for notes on this Chroma wrapper. Same pattern
    here — in-memory ephemeral client, fine for this demo dataset."""

    def __init__(self, embedder, collection_name="agentic_rag_demo"):
        self.embedder = embedder
        self.chroma_client = chromadb.Client()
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
        distances = results["distances"][0]
        return [
            {"text": doc, "score": 1 - dist}
            for doc, dist in zip(docs, distances)
        ]

# ---------- 4. Define the retrieval tool for the agent ----------

RETRIEVE_TOOL = {
    "name": "retrieve",
    "description": (
        "Search the knowledge base for relevant passages. "
        "Call this whenever you need factual information to answer the "
        "user's question. You may call it multiple times with different "
        "queries if the question has multiple parts or your first search "
        "wasn't sufficient."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A focused search query for the knowledge base",
            },
            "k": {
                "type": "integer",
                "description": "Number of passages to retrieve",
                "default": 5,
            },
        },
        "required": ["query"],
    },
}

# ---------- 5. Agent loop ----------

def run_agentic_rag(store, user_question, max_turns=6, verbose=True):
    messages = [{"role": "user", "content": user_question}]
    retrieved_log = []

    system_prompt = (
        "You are a research assistant. You have access to a `retrieve` tool "
        "that searches a knowledge base. Use it whenever you need facts you "
        "don't already have. Break complex questions into sub-queries and "
        "call `retrieve` multiple times if needed. Once you have enough "
        "information, give a final answer citing which retrieved passages "
        "you used. If the knowledge base doesn't contain the answer, say so "
        "explicitly rather than guessing."
    )

    for turn in range(max_turns):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            tools=[RETRIEVE_TOOL],
            messages=messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        # Check if the agent wants to call the tool
        tool_calls = [b for b in response.content if b.type == "tool_use"]

        if not tool_calls:
            # No tool call -> agent produced final answer
            final_text = "".join(
                b.text for b in response.content if b.type == "text"
            )
            return final_text, retrieved_log

        # Execute each tool call the agent requested
        tool_results = []
        for call in tool_calls:
            query = call.input["query"]
            k = call.input.get("k", 5)

            if verbose:
                print(f"[turn {turn}] agent retrieves: {query!r} (k={k})")

            results = store.search(query, k=k)
            retrieved_log.append({"query": query, "results": results})

            formatted = "\n\n".join(
                f"[score={r['score']:.3f}] {r['text']}" for r in results
            )

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": call.id,
                "content": formatted if formatted else "No results found.",
            })

        messages.append({"role": "user", "content": tool_results})

    return "Max turns reached without a final answer.", retrieved_log

# ---------- 6. Example usage ----------

if __name__ == "__main__":
    documents = [
        "The Eiffel Tower is located in Paris, France, and was completed in 1889.",
        "Gustave Eiffel's engineering firm designed the tower for the 1889 World's Fair.",
        "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "The Great Wall of China is over 13,000 miles long and was built over centuries.",
        "The Great Wall was primarily built to protect Chinese states from invasions.",
    ]

    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc, chunk_size=200))

    store = VectorStore(embedder)
    store.add(all_chunks)

    question = "Who built the Eiffel Tower and why was the Great Wall constructed?"
    answer, log = run_agentic_rag(store, question)

    print("\n=== FINAL ANSWER ===")
    print(answer)
    print(f"\n({len(log)} retrieval calls made)")
