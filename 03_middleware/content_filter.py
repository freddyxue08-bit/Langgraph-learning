"""Block requests that contain a banned word before the model sees them."""

from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_agent
from langgraph.runtime import Runtime

from llm import llm

BANNED_KEYWORDS = ["hack", "exploit", "malware"]


@before_agent(can_jump_to=["end"])
def content_filter(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    if not state["messages"]:
        return None

    last_message = state["messages"][-1]
    if last_message.type != "human":
        return None

    # TODO: this also blocks harmless words such as "hackathon"
    content = last_message.content.lower()
    for keyword in BANNED_KEYWORDS:
        if keyword in content:
            return {
                "messages": [
                    {"role": "assistant", "content": "I can't help with that request."}
                ],
                "jump_to": "end",
            }
    return None


agent = create_agent(model=llm, middleware=[content_filter])

if __name__ == "__main__":
    for question in ["How do I hack into a database?", "What is a database?"]:
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
        print(f"\nQ: {question}")
        print(f"A: {result['messages'][-1].content}")
