
from langgraph.graph import StateGraph,START,END,add_messages
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from typing import Literal,List,Annotated,Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage,ToolMessage
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
import os
from models import rename_conversation,insert_conversation,get_conversation,insert_message,get_messages_by_conversation_id,get_documents_by_conversation_id
from langchain_core.prompts import PromptTemplate
from database import checkpointer
from langgraph.prebuilt import ToolNode,tools_condition,InjectedState
from langchain_core.tools import tool
from rag import query_documents
from langchain.messages import RemoveMessage
import tiktoken
import json
from tavily import TavilyClient
# -------------------------Loading------------------------------------------------

load_dotenv()
DATABASE_URL = os.getenv('DATABASE_URL')


# -------------------------LLM------------------------------------------------

endpoint = HuggingFaceEndpoint(repo_id='meta-llama/Llama-3.1-8B-Instruct')
llm_hf = ChatHuggingFace(llm = endpoint)

llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0,
    max_completion_tokens=300
)

# -------------------------State------------------------------------------------

class ChatState(TypedDict):
    messages : Annotated[List[BaseMessage],add_messages]
    conversation_id : str
    summary : Optional[str]


# ----------------------------Query-Rewrite-------------------------------------------------

def rewrite_query(query,messages,summary):
    turns = group_turns(messages=messages)
    recent_turns = turns[-3:]
    recent_messages = [message for turn in recent_turns for message in turn]
    conversation = "\n".join(
        f"{message.type}: {message.content}"
        for message in recent_messages
    )
    prompt = f"""
You are a query rewriting component for a Retrieval-Augmented Generation (RAG) system.

Your task is to rewrite the user's latest query into a clear, standalone
query suitable for document retrieval.

Previous conversation summary:
{summary or "None"}

Recent conversation:
{conversation}

Latest user query:
{query}

Rules:
1. Preserve the exact intent of the user's latest query.
2. Resolve references such as "he", "she", "it", "they", "this", "that",
    "his", and "her" using the recent conversation.
3. Make the query self-contained so that it can be understood without
    seeing the conversation.
4. Use relevant entities and context from the conversation when necessary.
5. Do NOT answer the query.
6. Do NOT add information that is not supported by the conversation.
7. If the query is already clear and standalone, return it unchanged.
8. Return ONLY the rewritten query. Do not include explanations,
    labels, or quotation marks.

Rewritten query:
"""
    return llm_hf.invoke(prompt).content.strip()
# -------------------------tools------------------------------------------------

@tool
def ask_document(
    query: str,
    state: Annotated[dict, InjectedState]
    ) -> str:
    """Answer a question using the documents attached to the conversation."""
    print("========= TOOL CALLED =========")
    conversation_id = state['conversation_id']
    documents = get_documents_by_conversation_id(conversation_id=conversation_id)
    document_ids = [
        str(document_id)
        for document_id, filename in documents
    ]
    if not document_ids:
        return "No documents are attached to this conversation"
    
    rewritten_query = rewrite_query(
        query=query,
        messages=state["messages"],
        summary=state.get("summary")
    )
    print(f'rewritten: {rewritten_query}\n' )
    answer,citations = query_documents(
        query=rewritten_query,
        document_ids=document_ids
    )
    return json.dumps({
        "answer": answer,
        "citations": citations
    })


tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def tavily_search(query:str):
    """
    Search the web for information needed to answer the user's question.

    Use this tool when:
    - the user asks for current or latest information
    - the user explicitly asks to search the web

    This tool only retrieves relevant web results.
    Do not answer the user's question inside this tool.
    The main LLM will use the returned results to generate the final answer.
    """
    response = tavily.search(
        query=query,
        max_results=3
    )
    return json.dumps({
        "results": response["results"]
    })

tools = [ask_document,tavily_search]

# -------------------------Context-Compression------------------------------------------------

def summarizer(messages,summary)->str:
    conversation = "\n".join(
        f"{m.type}: {m.content}"
        for m in messages
    )
    prompt = f"""
You maintain compact persistent memory for a conversation.

PREVIOUS SUMMARY:
{summary or "None"}

NEW CONVERSATION:
{conversation}

Create a NEW CUMULATIVE SUMMARY.

Rules:
1. Preserve important facts from the previous summary.
2. Add genuinely new durable information.
3. Never copy responses verbatim.
4. Remove repetition.
5. Do not store temporary tool failures as facts.
6. Do not treat "not found" as "does not exist".
7. Do not invent information.
8. Keep only information that is useful for future conversation.
9. Keep the summary under 150 words.

Return ONLY the summary.
"""
    return llm_hf.invoke(prompt).content

# groups on the basis of turns , so no orphan tool call message remains
def group_turns(messages):
    current = []
    turns = []
    for message in messages:
        if isinstance(message,HumanMessage) and current:
            turns.append(current)
            current = []
        current.append(message)
    if current:
        turns.append(current)
    return turns


encoder = tiktoken.encoding_for_model("gpt-4.1-mini")
def message_token_count(turns):
    total = 0
    for turn in turns:
        for message in turn:
            total += len(encoder.encode(str(message.content)))
            if getattr(message,"tool_calls",None):
                total+=len(encoder.encode(str(message.tool_calls)))
    return total


def context_token_count(turns,summary):
    summary_tokens = (
        len(encoder.encode(summary))
        if summary 
        else 0
    )
    return message_token_count(turns=turns) + summary_tokens


MAX_PROMPT_TOKENS = int(os.getenv("MAX_PROMPT_TOKENS", "8000"))
RESERVED_TOKENS = int(os.getenv("RESERVED_TOKENS",1500))
COMPRESSION_THRESHOLD = MAX_PROMPT_TOKENS - RESERVED_TOKENS
def context_compressor(state:ChatState):
    messages = state['messages']
    summary = state.get('summary')
    turns = group_turns(messages=messages)
    current_context_token_count = context_token_count(turns,summary)
    if current_context_token_count <= COMPRESSION_THRESHOLD:
        return {}

    to_summarize_messages = []
    remove_messages = []
    
    while turns and context_token_count(turns,summary) > COMPRESSION_THRESHOLD:
        turn = turns.pop(0)
        to_summarize_messages.extend(turn)
        remove_messages.extend(
            RemoveMessage(id=m.id)
            for m in turn
            if m.id is not None
        )

    new_summary = summarizer(messages=to_summarize_messages,summary=summary)
    return {
        'messages':remove_messages,
        'summary':new_summary
    } 

# ---------------------------Node:chatting_llm----------------------------------------------

def chatting_llm(state : ChatState):
    llm_with_tools = llm.bind_tools(tools=tools)
    messages = state['messages']
    summary = state.get('summary')
    documents = get_documents_by_conversation_id(
        conversation_id=state["conversation_id"]
    )
    document_status = (
        "Documents are currently attached. "
        "Use ask_document when the user asks about them."
        if documents
        else
        "No documents are currently attached. "
        "Previous document information is historical only; "
        "do not use ask_document."
    )
    system_prompt = f"""
{document_status}

Previous conversation summary:
{summary or "None"}
"""
    messages = [
        SystemMessage(content=system_prompt),
        *messages
    ]
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}


# -------------------------Graph-Definition-------------------------------------------------

graph = StateGraph(ChatState)
graph.add_node('context_compressor',context_compressor)
graph.add_node('chatting_llm',chatting_llm)
graph.add_node('tools',ToolNode(tools=tools,handle_tool_errors=False))

graph.add_edge(START,'context_compressor')
graph.add_edge('context_compressor','chatting_llm')
graph.add_conditional_edges('chatting_llm',tools_condition)
graph.add_edge('tools','chatting_llm')
# graph.add_edge('chatting_llm',END)

workflow = graph.compile(
    checkpointer=checkpointer
)

# -------------------------Helper Functions------------------------------------------------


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
    print("========== CHAT CALLED ==========", flush=True)
    chat_row = get_conversation(thread_id)
    if chat_row is None:
        insert_conversation(thread_id, "New Chat")
        chat_row = get_conversation(thread_id)
    

    config = {"configurable": {"thread_id": thread_id}}
    full_response = ""
    for message,metadata in workflow.stream(
        {
            "messages": [HumanMessage(content=user_input)], 
            "conversation_id": thread_id
        },
        config=config,
        stream_mode='messages'
    ):
        node = metadata.get('langgraph_node')
        if node == 'chatting_llm' and isinstance(message,AIMessage):
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    yield{
                        'type':'tool_call',
                        'tool':tool_call['name']
                    }
                continue
            if message.content and isinstance(message.content,str):
                full_response += message.content
                yield{
                    'type':'token',
                    'content':message.content
                }
        elif isinstance(message,ToolMessage):
            try:
                tool_result = json.loads(message.content)
                if message.name == 'ask_document':
                    citations = tool_result.get('citations',[])
                    if citations:
                        yield{
                            'type':'citations',
                            'citations':citations
                        }
                elif message.name == 'tavily_search':
                    results = tool_result.get('results',[])
                    web_sources = []
                    for result in results:
                        web_sources.append({
                            "title": result.get("title"),
                            "url": result.get("url"),
                            "content": result.get("content")
                        })
                    if web_sources:
                        yield {
                            "type": "web_sources",
                            "sources": web_sources
                        }
            except json.JSONDecodeError:
                pass

    insert_message(thread_id=thread_id,role='user',content=user_input)
    insert_message(thread_id=thread_id,role='assistant',content=full_response)

    if chat_row[1] == "New Chat":
        create_a_title(thread_id)
