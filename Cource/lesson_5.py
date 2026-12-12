# Add chat history and memory logic
import os

from dotenv import load_dotenv
from langchain_classic.chains import create_retrieval_chain, history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import (
    create_history_aware_retriever,
)
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables from .env file
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("API key not found. Make sure .env file is set correctly.")


def get_document_from_url(url: str):
    loader = WebBaseLoader(url)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    split_docs = text_splitter.split_documents(docs)
    # print(f"Number of split documents: {len(split_docs)}")
    return split_docs


def create_vector_database(documents):
    embeddings = OpenAIEmbeddings(api_key=api_key)
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store


def create_chain(vector_database):
    model = ChatOpenAI(api_key=api_key, model="gpt-5.5", temperature=0)
    # create_retrieval_chain feeds the question in under the key "input",
    # and fills "context" itself with whatever the retriever returns.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answers the user's question base on the context: {context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    # Create output parser
    parser = StrOutputParser()
    chain = create_stuff_documents_chain(
        llm=model,
        prompt=prompt,
        document_variable_name="context",
        output_parser=parser,
    )
    # Create a chain that retrieves relevant documents from the vector database and then uses the chain to answer the question
    retriever = vector_database.as_retriever(search_kwargs={"k": 3})

    retriever_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        ("human", "Given the about conversation, generate a search query to look up in order to get information relevant to the conversation.")
    ])

    history_aware_retrievers = create_history_aware_retriever(
        llm=model, retriever=retriever, prompt=retriever_prompt
    )
    # retrieval_chain = retriever | chain
    retrieval_chain = create_retrieval_chain(
        retriever=history_aware_retrievers,
        combine_docs_chain=chain,
    )
    return retrieval_chain


def process_chat(chain, question, chat_history):
    # Only the question goes in: the retriever picks the relevant chunks out of the
    # vector database, so passing the whole document would defeat the point.
    response = chain.invoke({"input": question, "chat_history": chat_history})

    # The result is a dict with "input", "context" (the retrieved chunks) and "answer".
    # print(f"Retrieved {len(response['context'])} chunk(s) from the vector database")
    return response['answer']


if __name__ == "__main__":
    document_a = get_document_from_url(
        "https://byte93.pythonanywhere.com/articles/articles/threading"
    )

    vector_database = create_vector_database(document_a)

    chain = create_chain(vector_database)

    chat_history = []

    while True:
        user_input = input("You: \n ")
        if user_input == "/exit":
            break
        result = process_chat(chain, user_input, chat_history)
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=result))
        print(f"AI agent: \n {result}")
