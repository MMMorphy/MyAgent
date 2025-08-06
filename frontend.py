# frontend.py
import streamlit as st
from agent_workflow import app

st.title("个人知识库智能助手")
text = st.text_area("请输入文本内容")

if st.button("提交"):
    result = app.invoke({"text": text})
    st.write("### 分类：", result["classification"])
    st.write("### 实体：", result["entities"])
    st.write("### 摘要：", result["summary"])
    if result.get("rag_result"):
        st.write("### RAG 检索结果：", result["rag_result"])