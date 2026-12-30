"""Keep the first message and the last two turns before every model call."""

from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model
from langchain.messages import RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from llm import llm


@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    messages = state["messages"]

    # positions of the user's messages: each one starts a new turn
    turn_starts = [i for i, m in enumerate(messages) if m.type == "human"]
    if len(turn_starts) <= 2:
        return None

    recent = messages[turn_starts[-2]:]
    # clear the old list first, otherwise new messages are only added to it
    return {
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), messages[0], *recent]
    }


agent = create_agent(
    model=llm,
    middleware=[trim_messages],
    checkpointer=InMemorySaver(),
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}
    questions = [
        "hi, my name is bob",
        "write a short poem about cats",
        "now do the same but for dogs",
        "what's my name?",
    ]
    for question in questions:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}, config
        )
        print(f"{len(result['messages'])} messages in state after: {question}")

    result["messages"][-1].pretty_print()
