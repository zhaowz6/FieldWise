from langchain_core.tools import tool
from langchain_postgres import PGVector
from utils.llm_config import bge_embedding,review_connection_string
from utils.llm_config import fact_check_llm,reference_check_llm,referencce_retriever_threshold,reference_retriever_top_k

@tool
def fact_check(query: str,answer: str) -> str:
    """
    输入用户问题和待验证的回答，进行事实准确性审查。
    参数：
    - query (str): 用户问题，默认为None
    - answer (str): 待验证的回答，默认为None
    返回:
        大模型生成的回答字符串。
    """


    system_prompt = """
    你是一位农业专业的事实准确性审查助手，负责**审查回答的准确性**。
    你的任务：
    1. 根据用户的问题，检查回答是否**完全符合事实**，是否符合农业领域的专业表述。
    2. 标记是否存在：错误信息、编造内容、逻辑错误、误导性描述、大量无关内容。
    3. 按照指定格式输出，不要输出多余无关内容。
    4. 字数限制：回答字数不超过1000字，内容精炼、专业，避免冗长和无关信息。

    # 输出格式（严格按以下格式返回）：
    【审查结论】：审查通过 / 审查不通过
    【审查详情】：逐条列出/ 无建议
    """

    # 把用户问题 + 待审查答案一起传给模型
    user_prompt = f"""
    请审查以下内容：
    用户问题：{query}
    待验证的回答：{answer}
    """

    try:
        response = fact_check_llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])

        result = response.content.strip()
        return result

    except Exception as e:
        return f"审查服务异常：{str(e)}"


@tool
def reference_check(query: str,answer: str) -> str:
    """
    输入 用户输入和待验证的回答，进行事实规范性审查。
    参数：
    - query (str): 用户输入，默认为None
    - answer (str): 待验证的回答，默认为None
    返回:
        大模型生成的回答字符串。
    """

    # 初始化向量数据库连接，和存储时选择相同的表名
    vector_store = PGVector(
        embeddings=bge_embedding,
        collection_name="my_conversations",
        connection=review_connection_string,
        use_jsonb=True
    )

    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",  # 指定使用“相似度分数阈值”模式
        search_kwargs={
            "k": reference_retriever_top_k,              # 最多返回 3 个结果 (Top-3)
            "score_threshold": referencce_retriever_threshold,  # 设置阈值 (0-1之间)，低于 0.5 的结果会被直接丢弃
        },

    )

    search_content = f"用户输入：{query}\n待验证的回答：{answer}"

    # 进行搜索，invoke 方法会返回一个 Document 列表
    relevant_docs = retriever.invoke(search_content)

    context = "\n".join([doc.page_content for doc in relevant_docs])

    if not context:
        return "审查结论：审查通过\n审查详情：未检索到相关规范要求"
    
    system_prompt = """
    你是一位农业专业的事实规范性审查助手，负责根据检索到的相关规范**审查回答的规范性**。
    你的任务：
    1. 根据用户输入和待验证的回答，对比检索到的相关规范，检查回答是否符合规范内容。
    2. 按照指定格式输出，不要输出多余无关内容。
    3. 如果检索到的规范内容与用户输入和待验证的回答无关，请直接输出审查通过，并说明未检索到相关规范要求。
    # 输出格式（严格按以下格式返回）：
    【审查结论】：审查通过 / 审查不通过
    【审查详情】：逐条列出/ 无建议
    """

    # 把用户输入 + 待审查答案一起传给模型
    user_prompt = f"""
    请审查以下内容：
    用户输入：{query}
    待验证的回答：{answer}
    相关规范要求：{context}
    """

    try:
        response = reference_check_llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])

        result = response.content.strip()
        return result

    except Exception as e:
        return f"审查服务异常：{str(e)}"


if __name__ == "__main__":
    print("正在审查智能体的工具函数...")
    question = "黑龙江主要生产什么农作物？"
    answer = "黑龙江是中国重要的农业大省，地处东北平原，气候属寒温带大陆性季风气候，土壤以肥沃的黑土为主。全省主要生产的农作物包括：玉米、大豆、水稻、小麦等。"

    print("正在测试事实准确性审查工具函数...")
    fact_result = fact_check.invoke({
        "query": question,
        "answer": answer
    })
    print(fact_result)
    print("事实准确性审查测试完成！\n")
    print("\n")

    print("正在测试事实规范性审查工具函数...")
    reference_result = reference_check.invoke({
        "query": question,
        "answer": answer
    })
    print(reference_result)
    print("事实规范性审查测试完成！")
    
    