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


st.sidebar.title("Chats")
st.sidebar.divider(width='stretch')

if st.sidebar.button("New Chat"):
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
        "",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    if uploaded_files:
        st.session_state.show_upload = False
        for file in uploaded_files:
            add_document(file,st.session_state['thread_id'])
        st.rerun()

# documents_for_conversation_id = get_documents_by_conversation_id(st.session_state['thread_id'])
# with st.container(border=True):
#     st.markdown("**📄 Attached Documents**")
#     for document in documents_for_conversation_id:
#         st.write(document)

with st.container(border=True):
    st.markdown("**📄 Attached Documents**")
    documents = get_documents_by_conversation_id(st.session_state["thread_id"])
    for document_id, filename in documents:
        col1, col2 = st.columns([9, 1])
        with col1:
            st.write(f"📄 {filename}")
        with col2:
            if st.button(
                "X",
                key=f"remove_{document_id}"
            ):
                unlink_document_from_conversation(
                    conversation_id=st.session_state["thread_id"],
                    document_id=document_id
                )
                st.rerun()

user_input = st.chat_input("Enter the command")

if user_input:
    with st.chat_message('user'):
        st.write(user_input)
    chat(
        st.session_state["thread_id"],
        user_input
    )
    st.rerun()