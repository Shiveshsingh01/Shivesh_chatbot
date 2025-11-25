import os
from typing import List, Literal, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_community.utilities import OpenWeatherMapAPIWrapper
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.runnables import RunnableConfig

from config import GROQ_API_KEY
from vectorstore import get_retriever

# ---------------- WEATHER TOOL ----------------
os.environ["OPENWEATHERMAP_API_KEY"] = os.getenv("OPENWEATHERMAP_API_KEY", "")
weather_api = OpenWeatherMapAPIWrapper()

@tool
def weather_tool(location: str) -> str:
    """Get real-time weather information for a given city."""
    try:
        return weather_api.run(location)
    except Exception as e:
        return f"WEATHER_ERROR::{e}"

# ---------------- RAG TOOL ----------------
@tool
def rag_search_tool(query: str) -> str:
    try:
        retriever = get_retriever()
        docs = retriever.invoke(query, k=5)
        return "\n\n".join(d.page_content for d in docs)
    except Exception as e:
        return f"RAG_ERROR::{e}"

# ---------------- Structured Router ----------------
class RouteDecision(BaseModel):
    route: Literal["rag", "weather", "answer", "end"]
    reply: str | None = None

class RagJudge(BaseModel):
    sufficient: bool

os.environ["GROQ_API_KEY"] = GROQ_API_KEY
router_llm = ChatGroq(model="llama3-70b-8192", temperature=0).with_structured_output(RouteDecision)
judge_llm = ChatGroq(model="llama3-70b-8192", temperature=0).with_structured_output(RagJudge)
answer_llm = ChatGroq(model="llama3-70b-8192", temperature=0.7)

# ---------------- Agent State ----------------
class AgentState(TypedDict, total=False):
    messages: List[BaseMessage]
    route: Literal["rag", "weather", "answer", "end"]
    rag: str
    weather: str

# ---------------- Router Node ----------------
def router_node(state: AgentState, config: RunnableConfig) -> AgentState:
    query = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")

    system_prompt = """
You are a routing agent.
Choose one route:
- 'rag' → when user's question relates to knowledge stored in the document knowledge base.
- 'weather' → when user asks weather-like queries (e.g., "weather", "temperature", "rain", city climate).
- 'answer' → for greetings or simple questions.
- 'end' → for greetings like 'hi', 'hello'.
"""

    result: RouteDecision = router_llm.invoke([
        ("system", system_prompt),
        ("user", query)
    ])

    out = {"messages": state["messages"], "route": result.route}

    if result.route == "end":
        out["messages"] = state["messages"] + [AIMessage(content=result.reply or "Hello!")]

    return out

# ---------------- RAG Node ----------------
def rag_node(state: AgentState, config: RunnableConfig) -> AgentState:
    query = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    chunks = rag_search_tool.invoke(query)

    if chunks.startswith("RAG_ERROR::") or not chunks:
        return {**state, "rag": "", "route": "weather"}

    verdict: RagJudge = judge_llm.invoke([
        ("system", "Judge if retrieved info is sufficient."),
        ("user", chunks)
    ])

    next_route = "answer" if verdict.sufficient else "weather"

    return {**state, "rag": chunks, "route": next_route}

# ---------------- WEATHER Node ----------------
def weather_node(state: AgentState, config: RunnableConfig) -> AgentState:
    query = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    result = weather_tool.invoke(query)

    if result.startswith("WEATHER_ERROR::"):
        return {**state, "weather": "", "route": "answer"}

    return {**state, "weather": result, "route": "answer"}

# ---------------- FINAL ANSWER NODE ----------------
def answer_node(state: AgentState) -> AgentState:
    user_q = next(m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage))

    context_parts = []
    if state.get("rag"):
        context_parts.append("Knowledge Base:\n" + state["rag"])
    if state.get("weather"):
        context_parts.append("Weather Data:\n" + state["weather"])

    context = "\n\n".join(context_parts) or "No external context."

    prompt = f"""
Answer the user's question.

Question: {user_q}

Context:
{context}
"""

    ans = answer_llm.invoke([HumanMessage(content=prompt)]).content

    return {**state, "messages": state["messages"] + [AIMessage(content=ans)]}

# ---------------- BUILD AGENT GRAPH ----------------
def build_agent():
    g = StateGraph(AgentState)

    g.add_node("router", router_node)
    g.add_node("rag_lookup", rag_node)
    g.add_node("weather", weather_node)
    g.add_node("answer", answer_node)

    g.set_entry_point("router")

    g.add_conditional_edges(
        "router",
        lambda st: st["route"],
        {
            "rag": "rag_lookup",
            "weather": "weather",
            "answer": "answer",
            "end": END
        }
    )

    g.add_conditional_edges(
        "rag_lookup",
        lambda st: st["route"],
        {"answer": "answer", "weather": "weather"}
    )

    g.add_edge("weather", "answer")
    g.add_edge("answer", END)

    return g.compile(checkpointer=MemorySaver())

rag_agent = build_agent()
