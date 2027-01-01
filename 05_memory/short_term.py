"""Short-term memory: a checkpointer saves each chat under its thread_id."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START, END

from llm import llm


def assistant(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_edge(START, "assistant")
builder.add_edge("assistant", END)
graph = builder.compile(checkpointer=InMemorySaver())


def ask(question: str, thread_id: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [{"role": "user", "content": question}]}, config
    )
    print(f"[thread {thread_id}] You: {question}")
    print(f"[thread {thread_id}] AI:  {result['messages'][-1].content}\n")


if __name__ == "__main__":
    ask("Hi! I'm Patrick.", "1")
    ask("What's my name?", "1")  # same thread: it can see the first message
    ask("What's my name?", "2")  # new thread: nothing was saved here
