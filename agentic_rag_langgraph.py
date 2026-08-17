"""
agentic_rag_langgraph.py
--------------------------
Version 3: Same agent behavior as agentic_rag.py, rebuilt on
LangChain (retrieval/data layer) + LangGraph (agent orchestration).

Graph shape:

        ┌────────┐
   ┌───▶│ agent  │──────► END (final answer, no more tool calls)
   │    └───┬────┘
   │        │ tool_calls present
   │        ▼
   │    ┌────────┐
   └────│ tools  │
        └────────┘

Run:
    python agentic_rag_langgraph.py
"""

from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from llm_provider import get_llm, current_provider_label

print(f"[agentic_rag_langgraph] using LLM provider: {current_provider_label()}")

# ---------- 1. Build the retriever with LangChain ----------
# This version builds an in-memory Chroma collection fresh each run
# (no persist_directory) since it's just a small demo dataset. For
# persistence across runs, see ingest.py in Version 4, which uses
# a persist_directory and only needs to be re-run when source docs change.

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

raw_docs = [
    "The Eiffel Tower is located in Paris, France, and was completed in 1889.",
    "Gustave Eiffel's engineering firm designed the tower for the 1889 World's Fair.",
    "Python is a high-level programming language created by Guido van Rossum in 1991.",
    "The Great Wall of China is over 13,000 miles long and was built over centuries.",
    "The Great Wall was primarily built to protect Chinese states from invasions.",
]
documents = [Document(page_content=d) for d in raw_docs]

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
chunks = splitter.split_documents(documents)

vectorstore = Chroma.from_documents(chunks, embeddings, collection_name="demo_docs")
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ---------- 2. Define a retrieval tool LangChain-style ----------

@tool
def retrieve(query: str) -> str:
    """Search the knowledge base for passages relevant to the query."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant results found."
    return "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs))

tools = [retrieve]
tool_map = {t.name: t for t in tools}

# ---------- 3. LLM bound to the tool ----------

llm = get_llm(temperature=0)
llm_with_tools = llm.bind_tools(tools)

# ---------- 4. Graph state ----------

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ---------- 5. Nodes ----------

SYSTEM_PROMPT = (
    "You are a research assistant with access to a `retrieve` tool over a "
    "knowledge base. Use it whenever you need facts you don't already have. "
    "Break complex questions into sub-queries and call `retrieve` multiple "
    "times if needed. Once you have enough information, give a final answer "
    "citing which retrieved passages you used. If the knowledge base lacks "
    "the answer, say so explicitly."
)

def call_model(state: AgentState):
    messages = state["messages"]
    response = llm_with_tools.invoke(
        [HumanMessage(content=SYSTEM_PROMPT)] + list(messages)
        if not any(isinstance(m, AIMessage) for m in messages)
        else list(messages)
    )
    return {"messages": [response]}

def call_tools(state: AgentState):
    last_message = state["messages"][-1]
    tool_messages = []
    for call in last_message.tool_calls:
        result = tool_map[call["name"]].invoke(call["args"])
        tool_messages.append(
            ToolMessage(content=result, tool_call_id=call["id"])
        )
    return {"messages": tool_messages}

# ---------- 6. Routing logic ----------

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return END

# ---------- 7. Wire the graph together ----------

graph = StateGraph(AgentState)

graph.add_node("agent", call_model)
graph.add_node("tools", call_tools)

graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")  # loop back after retrieval

app = graph.compile()

# ---------- 8. Run ----------

if __name__ == "__main__":
    question = "Who built the Eiffel Tower and why was the Great Wall constructed?"

    result = app.invoke({"messages": [HumanMessage(content=question)]})

    print("=== FINAL ANSWER ===")
    print(result["messages"][-1].content)

    print("\n=== FULL TRACE ===")
    for m in result["messages"]:
        print(f"[{m.type}] {str(m.content)[:150]}")

    # Uncomment to see a Mermaid diagram of the graph structure:
    # print("\n=== GRAPH (paste into https://mermaid.live) ===")
    # print(app.get_graph().draw_mermaid())
