"""
coverage_gate.py
------------------
Enforces — rather than just requests — that the agent checks more than
one source category before it's allowed to finalize an answer to a
research-worthy question.

Both agentic_rag_full.py's SYSTEM_PROMPT and business_analyst_agent.py's
REPORT_SYSTEM_PROMPT already ASK the LLM to cross-check multiple
sources. That's a soft nudge: the LLM can still ignore it. This module
is the hard version — it's an actual graph node the LangGraph state
machine passes through, which can refuse to let the graph reach END
until enough distinct source categories have genuinely been used.

How it works: a "coverage_check" node sits between the agent proposing
a final answer and the graph actually ending. It inspects the message
history so far and classifies every tool call into one of three source
CATEGORIES (not raw tool names — list_db_schema and query_database
both count as "database", so calling both doesn't fake out the count):

    documents  <- retrieve_documents
    database   <- list_db_schema, query_database
    web        <- web_search

Decision logic:
  - If NO tools were called at all, the agent decided this question
    needed no research (e.g. a greeting, a general-knowledge question).
    That's respected — we don't force tool use on questions that
    plainly don't need it.
  - If tools WERE called but fewer than MIN_SOURCE_CATEGORIES distinct
    categories were touched, and we haven't already forced extra
    rounds MAX_COVERAGE_RETRIES times, inject an instruction telling
    the agent exactly which category it hasn't checked yet, and route
    back to the agent node instead of ending.
  - Once enough categories are covered, or the retry budget is used
    up, let the graph end. The retry cap is what prevents an infinite
    loop on a question where one of the categories will simply never
    have anything relevant.

Configure via .env:
    ENFORCE_MIN_SOURCES=on       # "off" disables the hard gate entirely
                                  # (falls back to prompt-only behavior)
    MIN_SOURCE_CATEGORIES=2      # how many distinct categories required
                                  # (there are only 3 total: documents,
                                  # database, web — so 2 means "at least
                                  # two of the three", not "all three")
    MAX_COVERAGE_RETRIES=1       # how many extra rounds the gate can force
                                  # per question, before giving up and
                                  # letting the graph end anyway
"""

import os
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.graph import END

TOOL_CATEGORIES = {
    "retrieve_documents": "documents",
    "web_search": "web",
    "list_db_schema": "database",
    "query_database": "database",
}
ALL_CATEGORIES = {"documents", "web", "database"}

ENFORCE_ENABLED = os.environ.get("ENFORCE_MIN_SOURCES", "on").lower() != "off"
MIN_SOURCE_CATEGORIES = min(
    int(os.environ.get("MIN_SOURCE_CATEGORIES", "2")), len(ALL_CATEGORIES)
)
MAX_COVERAGE_RETRIES = int(os.environ.get("MAX_COVERAGE_RETRIES", "1"))


def coverage_check(state: dict) -> dict:
    """
    LangGraph node function. Reads message history so far, decides
    whether enough source categories have genuinely been checked, and
    either allows the graph to end or injects a forcing instruction
    and loops back to the agent node for another round.
    """
    messages = state["messages"]

    if not ENFORCE_ENABLED:
        return {"needs_more_research": False}

    categories_used = set()
    tools_called_at_all = False
    for m in messages:
        if isinstance(m, ToolMessage):
            tools_called_at_all = True
            category = TOOL_CATEGORIES.get(getattr(m, "name", None))
            if category:
                categories_used.add(category)

    force_count = state.get("force_count", 0)

    # Respect questions the agent correctly judged need no tools at
    # all — don't force research that was never warranted.
    if not tools_called_at_all:
        return {"needs_more_research": False}

    if len(categories_used) >= MIN_SOURCE_CATEGORIES or force_count >= MAX_COVERAGE_RETRIES:
        return {"needs_more_research": False}

    missing = sorted(ALL_CATEGORIES - categories_used)
    print(
        f"  [coverage gate] only {len(categories_used)}/{MIN_SOURCE_CATEGORIES} "
        f"required source categories checked so far ({sorted(categories_used) or 'none'}) "
        f"— blocking final answer, forcing a check of: {missing}"
    )

    nudge = HumanMessage(content=(
        "Before giving your final answer: you have only drawn on these "
        f"source categories so far: {sorted(categories_used)}. Check at "
        f"least one more relevant category from {missing} if it could "
        "plausibly add useful information to this specific question, "
        "then give your final answer. Only mention a category that came "
        "back empty if that absence is itself useful to the user (e.g. "
        "'no news coverage found' when reputation was asked about) — "
        "otherwise just answer from whatever was actually relevant, "
        "without narrating every source you checked along the way."
    ))

    return {
        "messages": [nudge],
        "force_count": force_count + 1,
        "needs_more_research": True,
    }


def route_after_coverage(state: dict) -> str:
    """Conditional edge function: loop back to 'agent' if the gate forced
    more research, otherwise let the graph end."""
    return "agent" if state.get("needs_more_research") else END
