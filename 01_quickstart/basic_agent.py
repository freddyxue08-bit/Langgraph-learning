from langchain.agents import create_agent
from llm import llm

agent = create_agent(
    model=llm,
    system_prompt="You are a helpful assistant",
)

response = agent.invoke({"messages": [{"role": "user", "content": "hello"}]})
print(response["messages"][-1].content)
