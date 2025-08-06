import os
import asyncio
from typing import Dict
from langchain_community.vectorstores  import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.llms.base import LLM
from langchain.chains import RetrievalQA
from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
load_dotenv() 

llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
FAISS_INDEX_PATH = "./faiss_local_index"
# === 初始化 embedding 模型 ===
embedding_model = HuggingFaceEmbeddings(
    model_name="./local_bge/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
)


def _rag_query(text: str) -> str:
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH, 
        embeddings=embedding_model,
        allow_dangerous_deserialization=True)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=False,
    )

    result = qa_chain.invoke({"query": text})
    return result

# === 同步 RAG 节点 ===
def rag_query_node(state: Dict) -> Dict:
    print(">>> Entered rag_query_node with:", state["text"])
    query_text = state["text"]

    try:
        rag_result = asyncio.run(_rag_query(query_text))
    except Exception as e:
        print(">>> RAG error:", e)
        rag_result = f"Error during RAG: {str(e)}"

    return {"rag_result": rag_result}