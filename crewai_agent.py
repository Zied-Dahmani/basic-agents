import logging
import os

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

llm = LLM(
    model="gemini-2.0-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
    provider="google",
    verbose=True,
    response_model=None,
)


# Define the weather tool
@tool("Get Weather Tool")
def get_weather(city: str) -> str:
    """Get the weather status for the specified city."""
    return f"The weather in {city} is cloudy."


# Create the agent
# Create the agent
agent = Agent(
    role="Weather Assistant",
    goal="Find the city in user_message and call get_weather with it.",
    backstory=(
        "Extract only the city mentioned. "
        "If none, reply 'Please tell me which city you mean.' "
        "Call get_weather(city=city)."
    ),
    llm=llm,
    tools=[get_weather],
)

# Define the task
task = Task(
    description=(
        "Get the city from 'user_message' and call get_weather(city=city). "
        "If no city, reply 'Please tell me which city you mean.' "
        "Return only the tool's output."
    ),
    expected_output="Output from get_weather.",
    agent=agent,
)

# Create the crew
crew = Crew(
    agents=[agent],
    tasks=[task],
    verbose=True,
)

result = crew.kickoff(inputs={"user_message": "Is it sunny in London?"})
