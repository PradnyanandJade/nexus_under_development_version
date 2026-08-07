import streamlit as st
from chat_agent import workflow,get_messages_by_thread_id,chat
from langchain_core.messages import HumanMessage,AIMessage
from models import get_all_chats,insert_chat
import uuid


chats = get_all_chats()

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
    insert_chat(thread_id,"New Chat")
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


user_input = st.chat_input("Enter the command")

if user_input:
    with st.chat_message('user'):
        st.write(user_input)
    chat(
        st.session_state["thread_id"],
        user_input
    )
    st.rerun()