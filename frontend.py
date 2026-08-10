import streamlit as st
from chat_agent import workflow,get_messages_by_thread_id,chat
from langchain_core.messages import HumanMessage,AIMessage
from models import get_all_conversations,insert_conversation,add_document,get_documents_by_conversation_id,unlink_document_from_conversation
import uuid


chats = get_all_conversations()

if "thread_id" not in st.session_state:
    if chats:
        st.session_state["thread_id"] = chats[0][0]
    else:
        st.session_state["thread_id"] = None

if "latest_citations" not in st.session_state:
    st.session_state.latest_citations = []

if "latest_web_sources" not in st.session_state:
    st.session_state.latest_web_sources = []

st.sidebar.title("Nexus")
st.sidebar.divider(width='stretch')

if st.sidebar.button("New Chat"):
    st.session_state.latest_citations = []
    st.session_state.latest_web_sources = []
    thread_id = str(uuid.uuid4())
    st.session_state['thread_id'] = thread_id
    insert_conversation(thread_id,"New Chat")
    st.rerun()


if st.session_state["thread_id"] is None:
    st.info("Start a new chat from the sidebar.")
    st.stop()


for thread_id,title in chats:
    if thread_id == st.session_state['thread_id']:
        st.sidebar.success(title)
    else:
        if st.sidebar.button(title,key=thread_id,use_container_width=True):
            st.session_state.latest_citations = []
            st.session_state.latest_web_sources = []
            st.session_state['thread_id'] = thread_id
            st.rerun()


messages = get_messages_by_thread_id(st.session_state['thread_id'])

for message in messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

if st.session_state.get("latest_citations"):
    st.markdown("**Sources:**")
    for citation in st.session_state.latest_citations:
        filename = citation.get("filename", "Unknown")
        page = citation.get("page", "Unknown")
        content = citation.get("content", "")
        with st.expander(
            f"📄 {filename} — Page {page}"
        ):
            st.write(content)

if st.session_state.latest_web_sources:
    st.markdown("**🌐 Web Sources:**")
    for source in st.session_state.latest_web_sources:
        with st.expander(
            source.get("title", "Web Source")
        ):
            preview = source.get("content", "")
            if len(preview) > 300:
                preview = preview[:300] + "..."
            st.write(preview)
            url = source.get("url")
            if url:
                st.markdown(
                    f"[Read Full Reference]({url})"
                )


if "show_upload" not in st.session_state:
    st.session_state.show_upload = False


button_text = (
    "❌ Cancel"
    if st.session_state.show_upload
    else "📎 Add Document"
)
if st.button(button_text):
    st.session_state.show_upload = not st.session_state.show_upload 
    st.rerun()

if st.session_state.show_upload:
    uploaded_files = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    if uploaded_files:
        st.session_state.show_upload = False
        for file in uploaded_files:
            add_document(file,st.session_state['thread_id'])
        st.rerun()

with st.container(border=True):
    st.markdown("#### 📁 Attached Documents")
    documents = get_documents_by_conversation_id(
        st.session_state["thread_id"]
    )
    for document_id, filename in documents:
        col1, col2 = st.columns([10, 1])
        with col1:
            st.markdown(
                f"""
                <div style="
                    background-color: rgba(255,255,255,0.05);
                    padding: 6px 10px;
                    border-radius: 6px;
                ">
                    📄 <b>{filename}</b>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col2:
            if st.button("✕", key=f"remove_{document_id}"):
                unlink_document_from_conversation(
                    conversation_id=st.session_state["thread_id"],
                    document_id=document_id
                )
                st.rerun()

user_input = st.chat_input("Enter the command")

if user_input:
    st.session_state.latest_citations = []
    st.session_state.latest_web_sources = []

    with st.chat_message('user'):
        st.write(user_input)
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status_placeholder = st.empty()
        answer = ''
        citations = []
        web_sources = []

        for event in chat(
            thread_id=st.session_state['thread_id'],
            user_input=user_input
        ):
            if event["type"] == "tool_call":
                if event["tool"] == "ask_document":
                    status_placeholder.caption(
                        "🔎 Searching attached documents..."
                    )

                elif event["tool"] == "tavily_search":
                    status_placeholder.caption(
                        "🌐 Searching the web..."
                    )
            elif event["type"] == "token":
                status_placeholder.empty()
                answer += event["content"]
                response_placeholder.markdown(answer)
            elif event["type"] == "citations":
                citations = event["citations"]
            elif event["type"] == "web_sources":
                web_sources = event["sources"]
        

        st.session_state.latest_citations = citations
        st.session_state.latest_web_sources = web_sources
        status_placeholder.empty()

    st.rerun()
