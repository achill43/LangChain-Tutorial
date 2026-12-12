# Build an Agents
import os
from enum import Enum

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_openai_functions_agent
from langchain_classic.chains import create_retrieval_chain, history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import (
    create_history_aware_retriever,
)
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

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


@tool
def calculation(
    first_operator: float, second_operator: float, operation: OperationEnum
) -> float:
    """
        Perform simple mathematical operations (+, -, *, /) on two numbers.

    Args:
        first_operator (float): First operator for the operation
        second_operator (float): Second operator for the operation
        operation (OperationEnum): The mathematical operation to perform

    Returns:
        float: The result of the mathematical operation
    """
    print("Making a calculation...")
    if operation == OperationEnum.PLUSS:
        return first_operator + second_operator
    elif operation == OperationEnum.MINUS:
        return first_operator - second_operator
    elif operation == OperationEnum.MULTIPLICATION:
        return first_operator * second_operator
    else:
        return first_operator / second_operator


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

    agent_tools = [search_on_internet, calculation]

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
