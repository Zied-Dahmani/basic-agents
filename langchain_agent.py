from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
)


# Define the weather tool
@tool
def get_weather(city: str) -> str:
    """Get the weather status for the specified city."""
    if city.strip().lower() == "tunis":
        return "The weather in Tunis is sunny."
    else:
        return f"The weather in {city} is cloudy."


# Create the agent
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant that only answers weather questions by calling "
    "the get_weather tool. Always use the tool when asked about weather.",
)

# Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Is it sunny in Paris?"}]}
)

# Extract the final AI message
final_message = response["messages"][-1].content
print("🤖 Gemini Agent Result:")
print(final_message)
