import streamlit as st
import requests

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Simple RAG Chatbot", page_icon="🤖")
st.title("🤖 Simple RAG Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: upload document
with st.sidebar:
    st.header("Upload Document")
    doc_text = st.text_area("Paste text content", height=200)
    if st.button("Upload"):
        if doc_text.strip():
            with st.spinner("Saving..."):
                try:
                    r = requests.post(f"{API_URL}/upload", json={"text": doc_text}, timeout=60)
                    if r.status_code == 200:
                        st.success(f"Saved {r.json()['chunks_saved']} chunks")
                    else:
                        st.error(f"Upload failed: {r.text}")
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to backend")
        else:
            st.warning("Please paste some text first")

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{API_URL}/ask", json={"text": prompt}, timeout=60)
                if r.status_code == 200:
                    answer = r.json()["answer"]
                else:
                    answer = f"Error: {r.text}"
            except requests.exceptions.ConnectionError:
                answer = "Cannot connect to backend"
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})