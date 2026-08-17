"""
web_search_tool.py
-------------------
Web search tool for the agent, used as a fallback when the local
knowledge base doesn't have the answer.

Two backends are supported:

1. Tavily (recommended) — search API built specifically for LLM agents,
   returns clean summarized results. Needs a free API key:
   https://tavily.com (free tier: 1,000 searches/month)

2. DuckDuckGo (no API key needed) — used automatically if TAVILY_API_KEY
   isn't set. Lower quality results, rate-limited, but works with zero
   setup, which is handy for local dev/testing. Uses the `ddgs` package
   (the `duckduckgo_search` package was renamed to `ddgs` upstream — we
   try the new name first and fall back to the old one automatically).

Set TAVILY_API_KEY in your .env to use Tavily. Otherwise this falls
back to DuckDuckGo automatically — no code changes needed.
"""

import os

USE_TAVILY = bool(os.environ.get("TAVILY_API_KEY"))

if USE_TAVILY:
    from tavily import TavilyClient
    _tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
else:
    try:
        from ddgs import DDGS  # current package name
    except ImportError:
        from duckduckgo_search import DDGS  # older package name, still works but deprecated


def web_search(query: str, max_results: int = 5) -> str:
    """
    Runs a live web search and returns formatted results as a string
    ready to feed back to the LLM as a tool result.
    """
    if USE_TAVILY:
        return _search_tavily(query, max_results)
    else:
        return _search_duckduckgo(query, max_results)


def _search_tavily(query: str, max_results: int) -> str:
    response = _tavily_client.search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
    )
    results = response.get("results", [])
    if not results:
        return "No web results found."

    formatted = []
    for r in results:
        formatted.append(
            f"Title: {r.get('title', 'N/A')}\n"
            f"URL: {r.get('url', 'N/A')}\n"
            f"Content: {r.get('content', '')[:500]}"
        )
    return "\n\n---\n\n".join(formatted)


def _search_duckduckgo(query: str, max_results: int) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))

    if not results:
        return "No web results found."

    formatted = []
    for r in results:
        formatted.append(
            f"Title: {r.get('title', 'N/A')}\n"
            f"URL: {r.get('href', 'N/A')}\n"
            f"Content: {r.get('body', '')[:500]}"
        )
    return "\n\n---\n\n".join(formatted)


if __name__ == "__main__":
    backend = "Tavily" if USE_TAVILY else "DuckDuckGo"
    print(f"[web_search_tool] using backend: {backend}")
    print(web_search("current weather in Paris France"))
