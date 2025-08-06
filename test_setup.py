# import os
# from dotenv import load_dotenv
# from langchain_deepseek import ChatDeepSeek
# load_dotenv() 

# llm = ChatDeepSeek(model = "deepseek-chat")
# response = llm.invoke("Hello! Are you working?")
# print(response.content)

from huggingface_hub import snapshot_download

# 下载到指定文件夹，例如 ./local_bge
snapshot_download(repo_id="BAAI/bge-base-en-v1.5", local_dir="./local_bge", local_dir_use_symlinks=False)