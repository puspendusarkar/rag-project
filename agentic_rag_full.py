"""
agentic_rag_full.py
--------------------
The complete agentic RAG system. Claude is given FOUR tools and decides
which to use, in what order, and how many times, based on the question:

  1. retrieve_documents   -> vector search over your local docs
                              (PDF/DOCX/TXT/MD/CSV), reranked with a
                              cross-encoder for precision
  2. web_search            -> live internet search, for anything not
                              in your local knowledge base or that
                              needs current information
  3. list_db_schema        -> inspect what tables/columns exist in the
                              SQL database
  4. query_database        -> run a read-only SQL query for structured
                              /numerical questions

This mirrors how a real production agent typically works: unstructured
knowledge (docs) + structured knowledge (DB) + open-world knowledge
(web), with the agent routing each sub-question to the right source.

Run:
    python ingest.py              # build the Chroma index once
    python db_search_tool.py      # build the example SQLite DB once
    python agentic_rag_full.py    # run the agent
"""

from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool

from ingest import load_index
from reranker import rerank
from web_search_tool import web_search as _web_search
from db_search_tool import list_db_schema as _list_db_schema, query_database as _query_database
from llm_provider import get_llm, current_provider_label
from coverage_gate import coverage_check, route_after_coverage

print(f"[agentic_rag_full] using LLM provider: {current_provider_label()}")

# ---------- 1. Load the prebuilt vector index ----------
# Run `python ingest.py` first to create ./chroma_db
try:
    vectorstore = load_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 15})  # wide net, reranker narrows it
except Exception as e:
    print(f"[WARNING] Could not load Chroma index ({e}). Run `python ingest.py` first.")
    retriever = None


# ---------- 2. Define all four tools ----------

@tool
def retrieve_documents(query: str) -> str:
    """
    Search the local document knowledge base (PDFs, Word docs, text
    files, markdown, CSVs that have been ingested). Use this for
    questions about the content of the uploaded/ingested documents.
    Retrieval is wide then reranked, so results are precision-focused.
    """
    if retriever is None:
        return "Document index not loaded. Run `python ingest.py` first."

    candidates = retriever.invoke(query)
    if not candidates:
        return "No relevant documents found."

    candidate_dicts = [
        {"text": d.page_content, "source": d.metadata.get("source", "unknown")}
        for d in candidates
    ]

    reranked = rerank(query, candidate_dicts, top_k=5)

    formatted = []
    for r in reranked:
        formatted.append(
            f"[relevance={r['rerank_score']:.2f}] (source: {r['source']})\n{r['text']}"
        )
    return "\n\n---\n\n".join(formatted)


@tool
def web_search(query: str) -> str:
    """
    Search the live internet. Use this when the question needs current
    information (news, prices, recent events) or when the local
    document knowledge base doesn't contain the answer.
    """
    return _web_search(query, max_results=5)


@tool
def list_db_schema() -> str:
    """
    List all tables and columns in the SQL database. Call this BEFORE
    query_database if you don't already know the schema — you need to
    know real column/table names before writing SQL.
    """
    return _list_db_schema()


@tool
def query_database(sql: str) -> str:
    """
    Run a read-only SQL SELECT query against the database and return
    the results. Use this for structured/numerical questions (counts,
    sums, filters, joins) about data that lives in the database, e.g.
    customer records, orders, transactions. Only SELECT statements are
    permitted. Always call list_db_schema first if you're unsure of
    table/column names.
    """
    return _query_database(sql)


tools = [retrieve_documents, web_search, list_db_schema, query_database]
tool_map = {t.name: t for t in tools}

llm = get_llm(temperature=0)
llm_with_tools = llm.bind_tools(tools)


# ---------- 3. Graph state ----------

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    force_count: int              # how many extra rounds the coverage gate has forced
    needs_more_research: bool     # set by coverage_check to route back to agent or end


SYSTEM_PROMPT = """You are a research assistant with access to four tools:

1. retrieve_documents - search local ingested documents (PDFs, Word docs, etc)
2. web_search - search the live internet
3. list_db_schema - inspect the SQL database structure
4. query_database - run read-only SQL queries

Choose the right tool(s) for each part of the question:
- Use retrieve_documents for questions about content in the uploaded documents
- Use web_search for current events, prices, or anything not in the local docs
- Use list_db_schema then query_database for structured/numerical questions
  (counts, sums, filters over records like customers/orders/etc)

Do not stop at the first source that seems sufficient. If a question
could plausibly be informed by more than one source — for example, a
topic that might have relevant content in BOTH the documents and the
database, or where external/current context would strengthen or
challenge what internal sources say — check at least two relevant
sources before finalizing your answer, not just the one that matched
first. A single source returning something plausible-looking is not
the same as confirming it's the most complete or accurate answer
available. This matters most for questions with real business
consequences (policies, customer/financial data, decisions someone
might act on) — for a quick factual lookup with an obvious single
source, one relevant tool call is fine.

You can call multiple tools, and call the same tool multiple times with
different queries, if the question has multiple parts. Once you have
enough information, give a clear final answer and mention which
source(s) (documents / web / database) each part of your answer came
from, and note explicitly if a source you checked had nothing relevant
rather than silently omitting it. If none of your tools can answer
part of the question, say so explicitly rather than guessing.
"""


# ---------- 4. Nodes ----------

def call_model(state: AgentState):
    from agent_trace import log_llm_call

    messages = state["messages"]
    has_ai_message = any(isinstance(m, AIMessage) for m in messages)
    input_messages = (
        [HumanMessage(content=SYSTEM_PROMPT)] + list(messages)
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


# ---------- 5. Build the graph ----------
#
# agent -> (tool calls requested) -> tools -> back to agent
# agent -> (no tool calls, proposes final answer) -> coverage_check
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

app = graph.compile()


# ---------- 6. Run ----------

if __name__ == "__main__":
    from agent_trace import run_traced

    print("Agentic RAG ready. Type a question (or 'quit' to exit).\n")
    print("(Set AGENT_TRACE=off in .env to silence step-by-step logs.)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        result = run_traced(app, question)
        print(f"Agent: {result['answer']}\n")
