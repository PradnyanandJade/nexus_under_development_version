
from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from typing import TypedDict,Literal,List,Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
import os
from models import rename_chat,insert_chat,get_chat
from langchain_core.prompts import PromptTemplate


load_dotenv()
DATABASE_URL = os.getenv('DATABASE_URL')

# endpoint = HuggingFaceEndpoint(repo_id='meta-llama/Llama-3.1-8B-Instruct')
# llm = ChatHuggingFace(llm = endpoint)

llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0,
    max_completion_tokens=300
)


class ChatState(TypedDict):
    messages : Annotated[List[BaseMessage],add_messages]
    

def chatting_llm(state : ChatState):
    response = llm.invoke(state['messages'])
    return {'messages':[response]}



graph = StateGraph(ChatState)
graph.add_node('chatting_llm',chatting_llm)
graph.add_edge(START,'chatting_llm')
graph.add_edge('chatting_llm',END)
cm = PostgresSaver.from_conn_string(DATABASE_URL)
checkpointer = cm.__enter__()
checkpointer.setup()


workflow = graph.compile(checkpointer=checkpointer)

def get_messages_by_thread_id(thread_id):
    config = {'configurable':{'thread_id':thread_id}}
    state = workflow.get_state(config=config)
    if state is None:
        return []

    if state.values is None:
        return []
    chats = state.values.get('messages',[])
    return chats


rename_prompt = PromptTemplate.from_template("""
Generate a chat title.

Rules:
    - Maximum 3 short words.
    - Return only the title.
    - No quotes.

Messages:
    {messages}
        """)


def create_a_title(thread_id):
    messages = get_messages_by_thread_id(thread_id)
    conversation = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            conversation += f"User: {msg.content}\n"
        else:
            conversation += f"Assistant: {msg.content}\n"

    chain = rename_prompt | llm
    title = chain.invoke({"messages": conversation}).content
    rename_chat(
        thread_id=thread_id,
        title=title
    )

        
def chat(thread_id, user_input):
    config = {"configurable": {"thread_id": thread_id}}
    response = workflow.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
    )

    chat_row = get_chat(thread_id)

    if chat_row is None:
        insert_chat(thread_id, "New Chat")
        chat_row = get_chat(thread_id)

    if chat_row[1] == "New Chat":
        create_a_title(thread_id)

    return response["messages"][-1].content