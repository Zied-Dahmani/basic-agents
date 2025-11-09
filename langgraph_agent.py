from typing import Any, Dict, List, NotRequired, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph


# Define the state with optional fields for safety
class State(TypedDict, total=False):
    messages: NotRequired[List[BaseMessage]]
    response: NotRequired[Dict[str, Any]]
    final_answer: NotRequired[str]


load_dotenv()

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)


# Tool with docstring (required!)
@tool
def get_weather(city: str) -> str:
    """Get the weather status for the specified city."""
    if city.strip().lower() == "tunis":
        return "The weather in Tunis is sunny."
    else:
        return f"The weather in {city} is cloudy."


# Create the agent
agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt=(
        "You are a helpful assistant. For any weather-related question, always "
        "call the get_weather tool and respond only with its output."
    ),
)


# Node: Run agent
def run_agent_node(state: State) -> State:
    messages = state.get("messages", [])
    response = agent.invoke({"messages": messages})  # type: ignore
    return {"response": response}


# Node: Extract answer
def extract_answer_node(state: State) -> State:
    response = state.get("response", {})
    messages = response.get("messages", [])
    if not messages:
        return {"final_answer": "No answer received."}
    return {"final_answer": messages[-1].content}


# Build graph
graph = StateGraph(State)
graph.add_node("run_agent", run_agent_node)
graph.add_node("extract_answer", extract_answer_node)
graph.add_edge("run_agent", "extract_answer")
graph.add_edge("extract_answer", END)
graph.set_entry_point("run_agent")

# Compile and run
app = graph.compile()
result = app.invoke({"messages": [HumanMessage(content="Is it sunny in Tunis?")]})

print("🤖 LangGraph Agent Result:")
print(result["final_answer"])
