import os
from dotenv import load_dotenv

load_dotenv()


def _get_secret(name: str) -> str:
    if name in os.environ:
        return os.environ[name]
    import streamlit as st

    return st.secrets[name]


ANTHROPIC_API_KEY = _get_secret("ANTHROPIC_API_KEY")

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHAT_MODEL = "claude-sonnet-5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 4
