from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

import config

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using only the provided context.
If the context doesn't contain the answer, say you don't know — don't make things up.

Context:
{context}
"""


def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def answer_question(question: str, history: list[dict] | None = None) -> tuple[str, list]:
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.RETRIEVAL_K})
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})

    llm = ChatAnthropic(model=config.CHAT_MODEL, api_key=config.ANTHROPIC_API_KEY)
    response = llm.invoke(messages)
    return response.content, retrieved_docs
