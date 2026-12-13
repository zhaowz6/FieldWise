from typing import Any
from langchain_postgres import PGVector
from utils.llm_config import bge_embedding,review_connection_string


def save_long_memory(docs:list) -> dict[str, Any] | None:
    """
    将DOC存到数据库中
    """

    # 3. 存入数据
    # 注意：collection_name 相当于表名或分组名
    vector_db = PGVector.from_documents(
        embedding=bge_embedding,
        collection_name="my_conversations", # 这是一个逻辑分组名
        documents=docs, # 传入刚才定义的 doc 列表
        connection=review_connection_string,
        # 如果表已存在，它会自动把数据加进去；如果是第一次运行，它会创建表
        use_jsonb=True # 推荐开启，元数据存储更灵活
    )

    return {}

if __name__ == '__main__':
    print("开始测试保存长记忆到数据库...")
    # 1. 创建示例文档
    from langchain.schema import Document
    doc1 = Document(page_content="这是第一条对话内容", metadata={"role": "user", "timestamp": "2024-06-01T10:00:00Z"})
    doc2 = Document(page_content="这是第二条对话内容", metadata={"role": "assistant", "timestamp": "2024-06-01T10:01:00Z"})
    docs = [doc1, doc2]

    # 2. 调用保存函数
    result = save_long_memory(docs)
    print("保存结果:", result)
    print("测试结束！")
