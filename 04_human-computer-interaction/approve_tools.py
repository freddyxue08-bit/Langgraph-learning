import os
import uuid
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


_ = load_dotenv()


llm = ChatOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL"),
    model="gemini-3.8-flash",
)



@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


@tool
def calculate_bmi(weight_kg: float, height_m: float) -> float:
    """Calculate BMI given weight in kg and height in meters."""
    if height_m <= 0 or weight_kg <= 0:
        raise ValueError("height_m and weight_kg must be greater than 0.")
    return weight_kg / (height_m**2)


tool_agent = create_agent(
    model=llm,
    tools=[get_weather, add_numbers, calculate_bmi],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                
                "get_weather": False,
                
                "add_numbers": True,
                "calculate_bmi": {"allowed_decisions": ["approve", "reject"]},
            },
            description_prefix="Tool execution pending approval",
        ),
    ],
    checkpointer=InMemorySaver(),
    system_prompt="You are a helpful assistant",
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # add_numbers needs approval, so the agent pauses here
    result = tool_agent.invoke(
        {"messages": [{"role": "user", "content": "what is 12 + 30"}]}, config
    )
    print("PAUSED:", result["__interrupt__"][0].value["action_requests"])

    # approve it, and the agent continues from where it stopped
    result = tool_agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), config
    )
    print("ANSWER:", result["messages"][-1].content)
