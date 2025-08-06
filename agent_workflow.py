import os
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain.prompts import PromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain.schema import HumanMessage
from dotenv import load_dotenv
from rag_node import rag_query_node
from faiss_node import store_text_to_faiss_node
import re
load_dotenv() 

# from langchain.document_loaders import PyPDFLoader
# loader = PyPDFLoader("docs/doc_pdf1.pdf")
# pages = loader.load()

# print("加载PDF文档的页数:",len(pages))

class State(TypedDict):
    text: str
    classification: str
    entities: List[str]
    summary: str
    rag_result: str

llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

def classification_node(state: State):
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Classify the following text into one of the categories: News, Blog, Research, Question, or Other.\n\nText:{text}\n\nCategory:"
    )
    message = HumanMessage(content=prompt.format(text=state["text"]))
    full_response = llm.invoke([message]).content.strip()
    matches = re.findall(r"\*\*(.*?)\*\*", full_response)
    if matches:
        classification = matches[-1].strip().lower()
    else:
        # 未匹配成功，返回原始内容
        classification = full_response.strip().lower()
    
    print("模型原始分类响应：", full_response)
    print("提取后的分类标签：", classification)
    return {"classification": classification}

def entity_extraction_node(state: State):
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Extract all the entities (Person, Organization, Location) from the following text. Provide the result as a comma-separated list.\n\nText:{text}\n\nEntities:"
    )
    message = HumanMessage(content=prompt.format(text=state["text"]))
    entities = llm.invoke([message]).content.strip().split(", ")
    return {"entities": entities}

def summarization_node(state: State):
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text in one short sentence.\n\nText:{text}\n\nSummary:"
    )
    message = HumanMessage(content=prompt.format(text=state["text"]))
    summary = llm.invoke([message]).content.strip()
    return {"summary": summary}

workflow = StateGraph(State)
workflow.add_node("classification_node", classification_node)
workflow.add_node("entity_extraction", entity_extraction_node)
workflow.add_node("summarization", summarization_node)
workflow.add_node("rag_query_node", rag_query_node)
workflow.add_node("store_text_to_faiss_node", store_text_to_faiss_node)

workflow.set_entry_point("classification_node")

# 设置动态分支逻辑
def route_by_classification(state: State) -> str:
    if "question" in state["classification"].lower():
        return "rag_query_node"
    else:
        return "entity_extraction"

workflow.add_conditional_edges("classification_node", route_by_classification)
workflow.add_edge("rag_query_node", "entity_extraction")
workflow.add_edge("classification_node","entity_extraction")
workflow.add_edge("entity_extraction", "summarization")
workflow.add_edge("summarization", "store_text_to_faiss_node")
workflow.add_edge("store_text_to_faiss_node", END)

app = workflow.compile()

sample_text = """
在中国的抗议活动并不罕见，但通常会迅速被取缔，并在官方媒体及互联网上遭到审查。
江油市的示威活动迫使警方发表第二份声明，以澄清有关施暴者是律师和江油市一级警督女儿的传言。警方表示，这些说法是虚假的。
据警方发出的通报指，“核实后，3名违法人员的父母分别有2人无业、2人在省外务工、1人为本地售货员、1人为本地外卖员，所传违法人员父母职业身分信息为谣言。”
警方已对两名网民进行处罚，指他们“因造谣严重扰乱公共秩序、造成恶劣社会影响”。
一名上海律师在网文指出，此事件突显出中国官员面临的法律困境。"""
# sample_text = """OpenAI has announced the GPT-4 model, which is a large multimodal model that exhibits human-level performance on various professional benchmarks. It is developed to improve the alignment and safety of AI systems.
# additionally, the model is designed to be more efficient and scalable than its predecessor, GPT-3. The GPT-4 model is expected to be released in the coming months and will be available to the public for research and development purposes.
# """
state_input = {"text":sample_text}
result = app.invoke(state_input)

print("Classification:", result["classification"])
print("\nEntities:", result["entities"])
print("\nSummary:", result["summary"])
if result.get("rag_result"):
    print("\nRag Result:", result["rag_result"])




