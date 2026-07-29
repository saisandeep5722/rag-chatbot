import glob
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def load_pdfs(data_dir: str):
    documents = []
    for path in glob.glob(os.path.join(data_dir, "*.pdf")):
        documents.extend(PyPDFLoader(path).load())
    return documents


def main():
    documents = load_pdfs(config.DATA_DIR)
    if not documents:
        print(f"No PDFs found in {config.DATA_DIR}/. Add some and re-run.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    Chroma.from_documents(
        chunks,
        embeddings,
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.CHROMA_DIR,
    )
    print(f"Indexed {len(chunks)} chunks from {len(documents)} pages into {config.CHROMA_DIR}/")


if __name__ == "__main__":
    main()
