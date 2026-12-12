from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, Field
import operator
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages

model = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    keep_alive="30m"
)


class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]



def chat_node(state: ChatState):

    #take your query from state 
    messages = state['messages']

    #send to llm 
    response = model.invoke(messages)

    #response store state
    return{'messages': [response]}


checkpointer = InMemorySaver()
CONFIG = {'configurable': {'thread_id': '1'}}

graph = StateGraph(ChatState)
#add nodes 
graph.add_node('chat_node', chat_node)
#add edges 
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)


chatbot = graph.compile(checkpointer=checkpointer)
