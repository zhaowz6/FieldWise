from langchain_core.tools import tool
from langchain_postgres import PGVector
from utils.llm_config import bge_embedding,long_memory_connection_string,long_memory_retriever_threshold,long_memory_retriever_top_k
from langchain_core.runnables import RunnableConfig
from typing import Any

@tool
def search_long_memory(question: str,config: RunnableConfig) -> dict[str, Any]:
    """
    输入用户输入，检索长期记忆，得到历史相关的内容。
    参数：
    - query (str): 用户输入的输入，默认为None
    返回:
        可参考的历史记忆和用户输入。
    """
    
    # 初始化向量数据库连接，和存储时选择相同的表名
    vector_store = PGVector(
        embeddings=bge_embedding,
        collection_name="my_conversations",
        connection=long_memory_connection_string,
        use_jsonb=True
    )

    user_id = config.get("configurable", {}).get("thread_id")
    # 3. 配置检索器 (核心部分)
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",  # 指定使用“相似度分数阈值”模式
        search_kwargs={
            "k": long_memory_retriever_top_k,              # 最多返回 5 个结果 (Top-5)
            "score_threshold": long_memory_retriever_threshold,  # 设置阈值 (0-1之间)，低于 0.75 的结果会被直接丢弃
            "filter": {"user_id": user_id}
        },
    )
    # invoke 方法会返回一个 Document 列表
    relevant_docs = retriever.invoke(question)


    # 将检索到的文档内容拼接成字符串
    context = "\n".join([doc.page_content for doc in relevant_docs])
    if not context:
        context = "无相关历史记忆。"

    content = """历史记忆：
### 历史记忆
{context}

### 用户输入
{question}
""".format(context=context, question=question)
    return content



if __name__ == "__main__":
    print("正在测试主智能体长期记忆检索工具函数...")
    # 1. 测试问题
    question = "小麦每亩施肥多少？"
    
    # 2. 构造必须的 config（包含 user_id / thread_id）
    test_config = {
        "configurable": {
            "thread_id": "test_003"  # 这里填你要测试的用户ID
        }
    }
    
    # 3. 调用工具（Tool 调用方式必须用 .invoke()）
    result = search_long_memory.invoke({
        "question": question,
        "config": test_config
    })
    
    # 4. 输出结果
    print("=" * 50)
    print("检索结果：")
    print("=" * 50)
    print(result)