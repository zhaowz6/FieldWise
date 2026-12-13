from langchain.schema import Document
from graph_chat.state import State 
from typing import Any
from langchain_postgres import PGVector
from utils.llm_config import bge_embedding,long_memory_connection_string
from datetime import datetime
from langchain_core.messages import HumanMessage

from langchain_experimental.text_splitter import SemanticChunker
from utils.llm_config import long_memory_chunk_size,sentence_model
from langchain_core.runnables import RunnableConfig

class LongMemorySaver:

    # 自定义一个类，表示流程图的一个节点（复杂的）

    def __init__(self):
        """
        初始化助手的实例。
        :param user_id: 用户ID
        """
        self.text_splitter = SemanticChunker(
            sentence_model, breakpoint_threshold_type="percentile"
        )

    def __call__(self, state: State,config: RunnableConfig):
        """
        调用节点，将用户问题和模型回答，作为一个document存入向量数据库，保留用户的基本信息（如user_id、timestamp）作为metadata。
        :param state: 当前工作流的状态
        """
         # 要存的数据 
        answer = state['messages'][-1].content  # 从状态中提取主助理的回答
        question = next(m for m in reversed(state['messages']) if isinstance(m, HumanMessage)).content  # 从状态中提取用户的问题
        content_text = f"问题: {question}\n回答: {answer}"  # 将问题和回答合成一个文本
        user_id = config["configurable"]["thread_id"] 
        # 包装成document
        doc = Document(
            page_content=content_text, 
            metadata={
            "user_id": user_id, 
            "timestamp": datetime.now().isoformat()
            }
        )
        
        # 默认使用原始文档
        docs_to_store = [doc]

        # 如果内容超出了阈值，则按照语义再切割
        if len(doc.page_content) > long_memory_chunk_size:
            new_docs = self.text_splitter.split_documents([doc])
            # 如果切分成功，则使用切分后的文档列表
            if new_docs:
                docs_to_store = new_docs

        # 3. 存入数据
        vector_db = PGVector.from_documents(
            embedding=bge_embedding,
            collection_name="my_conversations", # 这是一个逻辑分组名
            documents=docs_to_store, # 传入刚才定义的 doc 列表
            connection=long_memory_connection_string,
            # 如果表已存在，它会自动把数据加进去；如果是第一次运行，它会创建表
            use_jsonb=True # 推荐开启，元数据存储更灵活,决定如何存储 Document 里的元数据
        )

        return {}

if __name__ == "__main__":
    from langchain_core.messages import HumanMessage, AIMessage

    print("=" * 60)
    print("开始测试 长期记忆保存 功能")
    print("=" * 60)

    test_messages = []
    test_messages.append(HumanMessage(content="今天天气怎么样？"))
    test_messages.append(AIMessage(content="今天天气很好，晴空万里。"))

    test_state: State = {
        "messages": test_messages,
        "thread_id": "test_001",
    }

    long_memory_save = LongMemorySaver()
    long_memory_save.__call__(test_state)

    print("\n✅ 测试完成！记忆成功保存")


