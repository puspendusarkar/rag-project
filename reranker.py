"""
reranker.py
-----------
Cross-encoder reranking step.

Why this matters: your vector search (bi-encoder / embedding similarity)
is fast but approximate — it embeds the query and each chunk *separately*
and compares vectors. A cross-encoder instead looks at the query and a
candidate chunk *together* in one forward pass, which is much more
accurate at judging true relevance, but too slow to run over your whole
database. So the standard pattern is:

    1. Vector search retrieves a wide net (e.g. top 20 candidates) - fast
    2. Cross-encoder reranks those 20 down to the best 3-5 - accurate
    3. Only the reranked top results go into the LLM prompt

This typically gives a noticeable bump in answer quality for minimal
extra latency, since the cross-encoder only runs on a handful of chunks.
"""

from sentence_transformers import CrossEncoder

# A small, fast, well-regarded reranking model. Swap for
# "cross-encoder/ms-marco-MiniLM-L-12-v2" for slightly higher quality
# at slightly higher latency, if you want the tradeoff.
_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


def _get_model():
    global _model
    if _model is None:
        print(f"[reranker] loading {_RERANKER_MODEL} (first call only)...")
        _model = CrossEncoder(_RERANKER_MODEL)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """
    candidates: list of dicts, each must have a "text" key
                (e.g. [{"text": "...", "score": 0.82, "source": "doc.pdf"}, ...])
    Returns the same dicts, sorted by cross-encoder relevance, truncated
    to top_k, each with an added "rerank_score" key.
    """
    if not candidates:
        return []

    model = _get_model()
    pairs = [[query, c["text"]] for c in candidates]
    scores = model.predict(pairs)

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)

    reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    # quick smoke test
    query = "When was the Eiffel Tower built?"
    candidates = [
        {"text": "The Eiffel Tower was completed in 1889 in Paris."},
        {"text": "Python is a programming language created in 1991."},
        {"text": "Gustave Eiffel designed the tower for the World's Fair."},
    ]
    results = rerank(query, candidates, top_k=2)
    for r in results:
        print(f"{r['rerank_score']:.3f}  {r['text']}")
