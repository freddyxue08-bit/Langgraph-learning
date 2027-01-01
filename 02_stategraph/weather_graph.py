from langchain.messages import SystemMessage
from langchain.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from llm import llm


@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

tools = [get_weather]

def assistant(state: MessagesState):
    messages = [SystemMessage("You are a helpful weather assistant.")] + state["messages"]
    return {"messages": [llm.bind_tools(tools).invoke(messages)]}

def should_continue(state: MessagesState):
    if state["messages"][-1].tool_calls:
        return "continue"
    return "end"


g = StateGraph(MessagesState)

# the two boxes
g.add_node("assistant", assistant)
g.add_node("tool_node", ToolNode(tools))

# the arrows: your turn
g.add_edge(START, "assistant")
g.add_conditional_edges("assistant", should_continue, {"continue": "tool_node", "end": END})
g.add_edge("tool_node", "assistant")

graph = g.compile()

result = graph.invoke({"messages": [{"role": "user", "content": "weather in SF?"}]})
for m in result["messages"]:
    m.pretty_print()