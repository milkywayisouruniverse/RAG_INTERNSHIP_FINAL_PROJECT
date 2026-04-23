import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from modules.hitl import needs_escalation

class GraphState(TypedDict):
    query: str
    context: str
    response: str
    escalate: bool


def process_node(state: GraphState, llm):
    query = state["query"]
    context = state["context"]

    if needs_escalation(query, context):
        return {
            **state,
            "response": "Your request needs a human support agent. Escalating now.",
            "escalate": True
        }

    prompt = f"""
You are a helpful customer support assistant.
Answer only using the given context.
If the answer is not in the context, say you do not know.

Context:
{context}

Question:
{query}
"""

    answer = llm.invoke(prompt).content

    return {
        **state,
        "response": answer,
        "escalate": False
    }


def output_node(state: GraphState):
    return state


def build_graph():
    api_key = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0
    )

    graph = StateGraph(GraphState)

    graph.add_node("process", lambda state: process_node(state, llm))
    graph.add_node("output", output_node)

    graph.set_entry_point("process")
    graph.add_edge("process", "output")
    graph.add_edge("output", END)

    return graph.compile()