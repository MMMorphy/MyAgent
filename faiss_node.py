import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from uuid import uuid4
from langchain_core.documents import Document
from typing import Dict
import os

embeddings = HuggingFaceEmbeddings(model_name="./local_bge/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
save_path = "./faiss_local_index"
_cached_vector_store = None

def load_or_create_vector_store() -> FAISS:
    global _cached_vector_store
    if _cached_vector_store is not None:
        return _cached_vector_store
    if os.path.exists(save_path) and os.path.exists(os.path.join(save_path, "index.faiss")):
        print("加载本地FAISS索引...")
        _cached_vector_store = FAISS.load_local(folder_path=save_path, embeddings=embeddings, allow_dangerous_deserialization=True)
    else:
        print("未检测到索引，初始化新索引")
        index = faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))
        _cached_vector_store = FAISS(
            embedding_function=embeddings,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={},
        )
    return _cached_vector_store

def store_text_to_faiss_node(state: Dict) -> Dict:
    vector_store = load_or_create_vector_store()
    classification = state.get("classification","").lower()
    if any (category in classification for category in ["news","blog","research"]):
        print("分类为知识类文本，入库到FAISS中")
        summary = state["summary"]
        classification = state["classification"]
        doc = Document(page_content=summary, metadata={"classification":classification})
        doc_id = str(uuid4())
        vector_store.add_documents(documents=[doc], ids=[doc_id])
        # 持久化保存
        vector_store.save_local(save_path)
        print(f"文本已存入向量库并持久化，ID={doc_id}")
    else:
        print("当前分类非知识类，不需要入库")
    return {}
    

