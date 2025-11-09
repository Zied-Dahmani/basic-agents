from dotenv import load_dotenv
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import FunctionTool

load_dotenv()

def get_weather_handler(city: str) -> str:
    if city.strip().lower() == "tunis":
        return "The weather in Tunis is sunny."
    else:
        return f"The weather in {city} is cloudy."


weather_tool = FunctionTool(get_weather_handler)

weather_agent = LlmAgent(
    name="WeatherAssistant",
    model="gemini-2.0-flash",
    description="A specialized agent that handles weather requests by calling the weather tool.",
    instruction="""You are a weather assistant.
    When the user asks about the weather in a city, extract the city name and call the get_weather_handler tool.
    Return the tool's response as your answer.""",
    tools=[weather_tool],
    output_key="final_answer",
)

pipeline = SequentialAgent(
    name="WeatherPipeline",
    sub_agents=[weather_agent],
)

root_agent = pipeline
