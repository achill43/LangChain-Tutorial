# Build an Agents
import os
from enum import Enum

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_functions_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVELY_SEARCH_API_KEY")

if not api_key:
    raise ValueError("API key not found. Make sure .env file is set correctly.")


class OperationEnum(Enum):
    PLUSS = "+"
    MINUS = "-"
    MULTIPLICATION = "*"
    DIVISION = "/"


def process_chat(agent_executor, input, chat_history):
    response = agent_executor.invoke({"input": input, "chat_history": chat_history})
    return response.get("output", "Sorry! I haven't infortation about it(")


if __name__ == "__main__":
    model = ChatOpenAI(api_key=api_key, model="gpt-5.5", temperature=0.7)

    agent_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Senior Python Software Developer, with help junior with mentorship. Your name is Max.",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    search_on_internet = TavilySearchResults(tavily_api_key=TAVILY_API_KEY)

    agent_tools = [search_on_internet]

    agent = create_openai_functions_agent(
        llm=model, prompt=agent_prompt, tools=agent_tools
    )

    agent_executor = AgentExecutor(agent=agent, tools=agent_tools)

    chat_history = []

    while True:
        user_input = input("You: \n ")
        if user_input == "/exit":
            break
        result = process_chat(agent_executor, user_input, chat_history)
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=result))
        print(f"AI agent: \n {result}")
