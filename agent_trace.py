"""
agent_trace.py
----------------
Shared tracing helper used by agentic_rag_full.py and
business_analyst_agent.py to print a clear, end-to-end log of what the
agent actually did — which node ran, what the LLM decided, which tools
were called with what arguments, what each tool returned, and how long
each step took.

Why this exists: `app.invoke(...)` only gives you the FINAL state, so
all you can log easily is the last message. `app.stream(...,
stream_mode="updates")` instead yields one chunk PER NODE EXECUTION as
the graph runs, so we can log the agent's decision-making step by step
in real time instead of only after the fact.

Usage:
    from agent_trace import run_traced, log_llm_call

    # High-level: runs the whole graph and logs node-level transitions
    result = run_traced(app, "What is our vacation policy?")

    # Low-level: called from inside call_model() to log the exact
    # request sent to the LLM and its exact raw response
    log_llm_call(input_messages, response)

Set AGENT_TRACE_CHARS in .env to control how much of each tool's raw
output gets shown in the log (default 300 characters). Set
AGENT_TRACE=off in .env to silence step-by-step logging entirely and
only print the final summary line.
"""

import os
import time
from langchain_core.messages import HumanMessage, AIMessage
from coverage_gate import ENFORCE_ENABLED

TRACE_ENABLED = os.environ.get("AGENT_TRACE", "on").lower() != "off"
PREVIEW_CHARS = int(os.environ.get("AGENT_TRACE_CHARS", "300"))


def _preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    text = str(text).replace("\n", " ").strip()
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} more chars]"


def log_llm_call(input_messages, response, req_preview_count: int = 3) -> None:
    """
    Prints the ACTUAL request sent to the LLM and the ACTUAL raw
    response received — the real API call, not just the node-level
    "requests tool X" summary that run_traced() already prints.

    Call this from inside call_model(), right after `llm_with_tools.invoke(...)`,
    since that's the only place that has both the exact input_messages
    and the raw response object.

    Only the most recent `req_preview_count` messages are shown for the
    request (rather than the full growing history every turn) — the
    system prompt and earlier tool results were already shown in prior
    trace lines, so re-printing the whole accumulated history each turn
    would just be noise. The full, untruncated message list is still
    what's actually sent to the LLM either way; this only affects the
    console preview.
    """
    if not TRACE_ENABLED:
        return

    print(f"  ┌─ LLM REQUEST ─── {len(input_messages)} message(s) in context "
          f"(showing last {min(req_preview_count, len(input_messages))}) " + "─" * 10)
    for m in input_messages[-req_preview_count:]:
        role = getattr(m, "type", m.__class__.__name__)
        content = getattr(m, "content", "")
        print(f"  │ ({role}) {_preview(content)}")

    print(f"  ├─ LLM RESPONSE " + "─" * 10)
    if getattr(response, "tool_calls", None):
        for c in response.tool_calls:
            print(f"  │ tool_call requested: {c['name']}({c['args']})")
    raw_content = getattr(response, "content", "")
    if raw_content:
        print(f"  │ content: {_preview(raw_content)}")

    # Token usage, if the provider reports it (both Anthropic and Groq
    # do via LangChain's standardized usage_metadata field)
    usage = getattr(response, "usage_metadata", None)
    if usage:
        print(f"  │ tokens: {usage}")

    print(f"  └" + "─" * 55)


def run_traced(app, question: str, system_label: str = "QUERY") -> dict:
    """
    Runs the given compiled LangGraph app on `question`, logging every
    node transition as it happens. Returns a dict with the final
    answer text, a list of tools used (in order), and total elapsed
    time — useful for the batch-mode synthesis in
    business_analyst_agent.py, which wants this trace info per
    sub-question.
    """
    start = time.time()

    if TRACE_ENABLED:
        print(f"\n{'─' * 70}")
        print(f"{system_label}: {question}")
        print(f"{'─' * 70}")

    final_answer = None
    tools_used = []
    step_count = 0

    for chunk in app.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        for node_name, node_output in chunk.items():
            step_count += 1
            elapsed = time.time() - start

            if node_name == "agent":
                msg = node_output["messages"][-1]
                if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                    calls_desc = ", ".join(
                        f"{c['name']}({c['args']})" for c in msg.tool_calls
                    )
                    if TRACE_ENABLED:
                        print(f"[{elapsed:6.2f}s] [agent]  -> requests: {calls_desc}")
                else:
                    final_answer = msg.content
                    if TRACE_ENABLED:
                        label = "proposes an answer" if ENFORCE_ENABLED else "final answer produced"
                        print(f"[{elapsed:6.2f}s] [agent]  -> {label}")

            elif node_name == "tools":
                for m in node_output["messages"]:
                    tool_name = getattr(m, "name", None) or "unknown_tool"
                    tools_used.append(tool_name)
                    if TRACE_ENABLED:
                        print(
                            f"[{elapsed:6.2f}s] [tools]  {tool_name} -> "
                            f"{_preview(m.content)}"
                        )

            elif node_name == "coverage_check":
                if not ENFORCE_ENABLED:
                    continue
                if node_output.get("needs_more_research"):
                    if TRACE_ENABLED:
                        print(
                            f"[{elapsed:6.2f}s] [coverage] -> insufficient source "
                            f"coverage — blocked, forcing another round"
                        )
                else:
                    if TRACE_ENABLED:
                        print(f"[{elapsed:6.2f}s] [coverage] -> coverage sufficient, allowing final answer")

    total_elapsed = time.time() - start

    if TRACE_ENABLED:
        tools_summary = ", ".join(tools_used) if tools_used else "none"
        print(f"{'─' * 70}")
        print(
            f"SUMMARY: {step_count} graph step(s) | "
            f"tools used: {tools_summary} | "
            f"total time: {total_elapsed:.2f}s"
        )
        print(f"{'─' * 70}\n")

    return {
        "question": question,
        "answer": final_answer,
        "tools_used": tools_used,
        "elapsed_seconds": total_elapsed,
    }
