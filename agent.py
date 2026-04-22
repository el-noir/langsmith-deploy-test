from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

from dotenv import load_dotenv
import os

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# -----------------------------
# Define State
# -----------------------------
class AgentState(TypedDict):
    messages: List

# -----------------------------
# Tools (extend this later)
# -----------------------------
@tool
def calculator(query: str) -> str:
    """Simple calculator tool"""
    try:
        return str(eval(query))
    except Exception:
        return "Error in calculation"

tools = [calculator]

# -----------------------------
# LLM
# -----------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, groq_api_key=groq_api_key) if groq_api_key else None

# -----------------------------
# Agent Node
# -----------------------------
def agent_node(state: AgentState):
    messages = state["messages"]

    if llm is None:
        response = AIMessage(content="Set GROQ_API_KEY to use ChatGroq.")
    else:
        response = llm.invoke(messages)

    return {
        "messages": messages + [response]
    }

# -----------------------------
# Graph
# -----------------------------
builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)

builder.set_entry_point("agent")
builder.add_edge("agent", END)

graph = builder.compile()