import os

import streamlit as st

import config
import ingest
from rag import answer_question

st.set_page_config(page_title="RAG Chatbot")
st.title("RAG Chatbot")

index_missing = not os.path.isdir(config.CHROMA_DIR) or not os.listdir(config.CHROMA_DIR)
if index_missing:
    if os.path.isdir(config.DATA_DIR) and os.listdir(config.DATA_DIR):
        with st.spinner("Building index from documents (first run only)..."):
            ingest.main()
    else:
        st.warning(
            f"No documents found in `{config.DATA_DIR}/`. Add PDFs there and rerun."
        )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            history = st.session_state.messages[:-1]
            reply, sources = answer_question(question, history)
            st.markdown(reply)
            with st.expander("Sources"):
                for doc in sources:
                    page = doc.metadata.get("page", "?")
                    source = doc.metadata.get("source", "unknown")
                    st.caption(f"{source} (page {page})")
                    st.text(doc.page_content[:300])

    st.session_state.messages.append({"role": "assistant", "content": reply})
