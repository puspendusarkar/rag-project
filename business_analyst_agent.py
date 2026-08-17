"""
business_analyst_agent.py
---------------------------
A business-analysis-oriented agent built on top of the same four tools
as agentic_rag_full.py (documents, web, database), but instead of a
short conversational answer, it produces a structured ANALYSIS REPORT
for each business question — pulling whatever mix of documents,
database records, and live web data is relevant, and clearly labeling
where each piece of the report came from.

Two modes:

  1. INTERACTIVE — ask one question, get one report, repeat.
       python business_analyst_agent.py

  2. BATCH — give it a list of business questions (one per line in a
     text file), it researches each one, then produces a SINGLE
     combined report that synthesizes findings across all of them
     (an overarching executive summary, per-question findings, and
     cross-cutting insights/recommendations).
       python business_analyst_agent.py --batch questions.txt

Reports are printed to the console only (no files are written) — pipe
the output to a file yourself if you want to save it, e.g.:
       python business_analyst_agent.py --batch questions.txt > report.md

Prerequisites (same as agentic_rag_full.py):
    python ingest.py              # build the Chroma index from ./data
    python db_search_tool.py      # build the example SQLite DB
"""

from dotenv import load_dotenv
load_dotenv()

import argparse
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# Reuse the exact same tool implementations as agentic_rag_full.py so
# behavior (reranking, DB safety guard, web search backend) stays
# identical. Importing this module is safe — its interactive loop is
# wrapped in `if __name__ == "__main__"`, so nothing runs on import.
from agentic_rag_full import (
    retrieve_documents,
    web_search,
    list_db_schema,
    query_database,
)
from llm_provider import get_llm, current_provider_label
from coverage_gate import coverage_check, route_after_coverage

print(f"[business_analyst_agent] using LLM provider: {current_provider_label()}")

tools = [retrieve_documents, web_search, list_db_schema, query_database]
tool_map = {t.name: t for t in tools}

# Plain (no tools bound) LLM, used only for the final batch-synthesis
# step, which is pure writing/reasoning over already-gathered findings.
llm_plain = get_llm(temperature=0)
llm_with_tools = get_llm(temperature=0).bind_tools(tools)


# ---------- 1. Report-writing system prompt ----------
#
# This is the main difference from agentic_rag_full.py: instead of a
# short conversational answer, the agent is instructed to produce a
# structured business analysis report with clearly labeled sections
# and source attribution.

REPORT_SYSTEM_PROMPT = """You are a senior business analyst. You have access to four research tools:

1. retrieve_documents - search the company's internal documents (PDFs, Word docs, etc)
2. web_search - search the live internet for external/market context
3. list_db_schema - inspect the structure of the company's database
4. query_database - run read-only SQL queries against company data

Your job: given a business question, research it THOROUGHLY using
whichever tools are relevant — you may call several, and call the same
tool multiple times with different queries if the question has
multiple angles. Use list_db_schema before query_database if you don't
already know the schema.

Thoroughness requirement: do not stop as soon as one source returns a
plausible-looking answer. Business conclusions built on a single
source are weaker than ones cross-checked across sources. Before
finalizing a report:
- If the question could relate to company records (customers, orders,
  financials, policies) AND could also have relevant context in
  internal documents, check BOTH the database and the documents, even
  if the first one you tried seemed sufficient.
- If external/market context (competitor behavior, industry norms,
  current pricing, recent news) would help validate or contextualize
  what your internal sources say, check web_search too rather than
  relying only on internal data.
- Only skip a source if it's clearly irrelevant to the question, not
  because another source already gave you a workable-sounding answer.
- If a source you checked turned out to have nothing relevant, that's
  a normal outcome — say so explicitly in Risks & Limitations rather
  than pretending it wasn't checked. The goal is genuine
  cross-examination of the available context, not exhaustively
  querying every tool regardless of relevance.

Once you have gathered enough information, produce a structured
analysis report in this format:

## Executive Summary
2-3 sentences giving the bottom-line answer / takeaway.

## Key Findings
Bullet points of concrete findings, each one tagged with its source in
brackets, e.g. "[Internal Docs]", "[Database]", "[Web]". Be specific —
cite numbers, dates, and figures you actually retrieved rather than
general statements.

## Analysis
A short paragraph interpreting what the findings mean for the
business — connect the dots between sources where relevant, and note
where multiple sources agree or where one source adds context the
other lacked.

## Risks & Limitations
Note any gaps: sources that had no relevant data, information that
may be outdated, assumptions you had to make, or relevant sources you
were unable to fully cross-check.

## Recommendations
1-3 concrete, actionable next steps based on the findings.

## Sources Used
A short list of which tools/sources were consulted, including any that
were checked but returned nothing relevant.

If none of your tools return relevant information for part of the
question, say so explicitly in Risks & Limitations rather than
guessing or fabricating data.
"""


# ---------- 2. Graph state & nodes (same shape as agentic_rag_full.py) ----------

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    force_count: int              # how many extra rounds the coverage gate has forced
    needs_more_research: bool     # set by coverage_check to route back to agent or end


def call_model(state: AgentState):
    from agent_trace import log_llm_call

    messages = state["messages"]
    has_ai_message = any(isinstance(m, AIMessage) for m in messages)
    input_messages = (
        [HumanMessage(content=REPORT_SYSTEM_PROMPT)] + list(messages)
        if not has_ai_message
        else list(messages)
    )
    response = llm_with_tools.invoke(input_messages)
    log_llm_call(input_messages, response)
    return {"messages": [response]}


def call_tools(state: AgentState):
    last_message = state["messages"][-1]
    tool_messages = []
    for call in last_message.tool_calls:
        try:
            result = tool_map[call["name"]].invoke(call["args"])
        except Exception as e:
            result = f"Tool execution failed: {e}"
        tool_messages.append(
            ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": tool_messages}


def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "coverage_check"


# agent -> (tool calls requested) -> tools -> back to agent
# agent -> (no tool calls, proposes final report) -> coverage_check
#   coverage_check -> (coverage insufficient, retry budget left) -> back to agent
#   coverage_check -> (coverage sufficient, or retry budget used up) -> END

graph = StateGraph(AgentState)
graph.add_node("agent", call_model)
graph.add_node("tools", call_tools)
graph.add_node("coverage_check", coverage_check)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "coverage_check": "coverage_check"})
graph.add_edge("tools", "agent")
graph.add_conditional_edges("coverage_check", route_after_coverage, {"agent": "agent", END: END})

report_app = graph.compile()


# ---------- 3. Single-question mode ----------

def generate_report(question: str) -> dict:
    """
    Runs the full research + report-writing loop for one question.
    Returns a dict with the final report text plus a trace of which
    tools were called, for use in batch synthesis.
    """
    from agent_trace import run_traced

    traced = run_traced(report_app, question, system_label="RESEARCHING")

    return {
        "question": question,
        "report": traced["answer"],
        "tools_used": traced["tools_used"],
    }


# ---------- 4. Batch mode ----------

def generate_batch_report(questions: list[str]) -> str:
    """
    Researches each question independently (so each gets full tool
    access and its own investigation), then makes ONE additional LLM
    call with no tools — pure synthesis — to combine everything into
    a single cohesive report rather than just concatenating N reports.
    """
    print(f"Researching {len(questions)} question(s)...\n")

    individual_results = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q}")
        individual_results.append(generate_report(q))
        print()

    # Build the synthesis prompt from all individual findings
    findings_block = "\n\n".join(
        f"### Question {i+1}: {r['question']}\n\n"
        f"Research findings:\n{r['report']}\n\n"
        f"Tools consulted: {', '.join(r['tools_used']) if r['tools_used'] else 'none'}"
        for i, r in enumerate(individual_results)
    )

    synthesis_prompt = f"""You are a senior business analyst. Below is research
already gathered (from internal documents, the company database, and
web search) for {len(questions)} separate business questions.

Your job now is NOT to re-research anything — just synthesize what's
already here into ONE cohesive business analysis report that covers
all the questions together. Look for connections, contradictions, or
compounding insights across the individual findings, not just a
question-by-question recap.

Structure your combined report as:

## Executive Summary
A few sentences giving the overall picture across all questions.

## Findings by Topic
Organize findings thematically (not necessarily one-per-question) —
group related findings together, each tagged with its source in
brackets like "[Internal Docs]", "[Database]", "[Web]".

## Cross-Cutting Insights
Anything that connects across the different questions — patterns,
tensions, or reinforcing evidence.

## Risks & Limitations
Gaps or caveats across the research as a whole.

## Recommendations
Concrete next steps that address the combined picture, not just each
question in isolation.

## Sources Used
Which tools were consulted overall.

--- RAW RESEARCH FINDINGS ---

{findings_block}
"""

    print("Synthesizing combined report...\n")
    response = llm_plain.invoke([HumanMessage(content=synthesis_prompt)])
    return response.content


# ---------- 5. CLI ----------

def main():
    parser = argparse.ArgumentParser(description="Business Analyst Agent")
    parser.add_argument(
        "--batch",
        metavar="FILE",
        help="Path to a text file with one business question per line. "
             "Produces one combined report instead of running interactively.",
    )
    args = parser.parse_args()

    if args.batch:
        with open(args.batch, "r") as f:
            questions = [line.strip() for line in f if line.strip()]

        if not questions:
            print(f"No questions found in {args.batch}")
            return

        report = generate_batch_report(questions)
        print("=" * 70)
        print("COMBINED BUSINESS ANALYSIS REPORT")
        print("=" * 70)
        print(report)

    else:
        print("Business Analyst Agent — interactive mode.")
        print("Ask a business question and get a structured analysis report.")
        print("Type 'quit' to exit.\n")

        while True:
            question = input("Business question: ").strip()
            if question.lower() in ("quit", "exit"):
                break
            if not question:
                continue

            result = generate_report(question)
            print("\n" + "=" * 70)
            print("ANALYSIS REPORT")
            print("=" * 70)
            print(result["report"])
            print()


if __name__ == "__main__":
    main()
