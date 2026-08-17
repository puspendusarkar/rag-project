"""
llm_provider.py
-----------------
Single place that decides which LLM backend Versions 3-5 use, based on
the LLM_PROVIDER env var. This lets you run the exact same agent code
against either:

  - Anthropic's Claude (paid API, best quality/tool-use reliability)
  - Groq (free tier, no credit card, very fast, open-source models)

Set in your .env:
    LLM_PROVIDER=anthropic     (default if unset)
    LLM_PROVIDER=groq

Why llama-3.3-70b-versatile as the Groq default: it's one of the Groq
models with solid tool-calling support, which matters here since every
agent in this project relies on the LLM reliably deciding to call
retrieve_documents / web_search / query_database. Smaller/older Groq
models are noticeably less reliable at tool use.

Note on rate limits: Groq's free tier is roughly 30 requests/minute.
Every tool call your agent makes is a separate request back to the
LLM (agent -> tool -> agent -> tool -> ... -> final answer), so a
question that needs 3-4 tool calls can burn through several requests
per question. Fine for POC/testing; you'll hit 429s faster than with
a paid tier if you hammer it in a tight loop.
"""

import os

PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic").lower()

ANTHROPIC_MODEL = "claude-sonnet-5"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_llm(temperature: float = 0):
    """Returns a LangChain chat model instance for whichever provider is configured."""
    if PROVIDER == "groq":
        from langchain_groq import ChatGroq
        if not os.environ.get("GROQ_API_KEY"):
            raise ValueError(
                "LLM_PROVIDER=groq but GROQ_API_KEY is not set. "
                "Get a free key at https://console.groq.com and add it to .env"
            )
        return ChatGroq(model=GROQ_MODEL, temperature=temperature)

    elif PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=ANTHROPIC_MODEL, temperature=temperature)

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{PROVIDER}'. Use 'anthropic' or 'groq'."
        )


def current_provider_label() -> str:
    if PROVIDER == "groq":
        return f"Groq ({GROQ_MODEL})"
    return f"Anthropic ({ANTHROPIC_MODEL})"


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    print(f"[llm_provider] active provider: {current_provider_label()}")
    llm = get_llm()
    response = llm.invoke("Say hello in exactly five words.")
    print(f"[llm_provider] test response: {response.content}")
