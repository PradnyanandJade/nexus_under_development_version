
from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from typing import Literal,List,Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
import os
from models import rename_conversation,insert_conversation,get_conversation,insert_message,get_messages_by_conversation_id,get_documents_by_conversation_id
from langchain_core.prompts import PromptTemplate
from database import checkpointer
from langgraph.prebuilt import ToolNode,tools_condition,InjectedState
from langchain_core.tools import tool
from rag import query_documents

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
    conversation_id : str


# -------------------------tool------------------------------------------------
@tool
def ask_document(query:str,state:Annotated[ChatState,InjectedState]) -> str:
    """Answer a question using the documents attached to the conversation."""
    conversation_id = state['conversation_id']
    documents = get_documents_by_conversation_id(conversation_id=conversation_id)
    document_ids = [
        str(document_id)
        for document_id, filename in documents
    ]
    if not document_ids:
        return "No documents are attached to this conversation"
    return query_documents(
        query=query,
        document_ids=document_ids
    )
# -------------------------tool------------------------------------------------

tools = [ask_document]

def chatting_llm(state : ChatState):
    llm_with_tools = llm.bind_tools(tools=tools)
    response = llm_with_tools.invoke(state['messages'])
    return {'messages':[response]}



graph = StateGraph(ChatState)
graph.add_node('chatting_llm',chatting_llm)
graph.add_node('tools',ToolNode(tools=tools))

graph.add_edge(START,'chatting_llm')
graph.add_conditional_edges('chatting_llm',tools_condition)
graph.add_edge('tools','chatting_llm')
# graph.add_edge('chatting_llm',END)

workflow = graph.compile(
    checkpointer=checkpointer
)


def get_messages_by_thread_id(thread_id):
    data = get_messages_by_conversation_id(thread_id=thread_id)
    messages = []
    for role, content in data:
        if role == "assistant":
            messages.append(AIMessage(content=content))
        elif role == "user":
            messages.append(HumanMessage(content=content))
    return messages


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
    rename_conversation(
        thread_id=thread_id,
        title=title
    )

        
def chat(thread_id, user_input):
    chat_row = get_conversation(thread_id)
    if chat_row is None:
        insert_conversation(thread_id, "New Chat")
        chat_row = get_conversation(thread_id)
    if chat_row[1] == "New Chat":
        create_a_title(thread_id)

    config = {"configurable": {"thread_id": thread_id}}
    response = workflow.invoke({
            "messages": [HumanMessage(content=user_input)], 
            "conversation_id": thread_id
        },
        config=config
    )

    insert_message(thread_id=thread_id,role='user',content=user_input)
    insert_message(thread_id=thread_id,role='assistant',content=response["messages"][-1].content)
    return response["messages"][-1].content