from langchain_core.tools import tool
from utils.llm_config import water_productivity_llm,cultivation_llm
@tool
def water_productivity_search(query: str) -> str:
    """
    water_productivity_search：根据用户输入的问题，调用大模型，得到有关水分生产力问题的回答。
    参数：
    - query (str): 用户输入和水分生产力相关的问题，默认为None
    返回:
        大模型生成的回答字符串。
    """

    system_prompt = """
    你是一位农业专业有关水分生产力的专家，负责**解答用户关于水分生产力的相关问题**。
    生成的回答只包含文字、数字类型，不要包含表格类型。
    """
    user_prompt = f"""
    请利用专业知识回答问题：{query}
    """
    try:
        response = water_productivity_llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}])
        
        result= response.content  # 提取回答内容
    except Exception as e:
        result = f"水分生产力查询服务异常：{str(e)}"
    return result


@tool
def climate_crop_area_search(query: str) -> str:
    """
    climate_crop_area_search：根据用户输入的问题，调用大模型，得到有关气候、农作物、地域问题、种植结构、栽培管理问题的回答。
    参数：
    - query (str): 有关种植结构、栽培管理、品种布局、田间管理、水肥配套技术等相关问题，默认为None
    返回:
        大模型生成的回答字符串。
    """

    system_prompt = """
    你是一位农业专业有关气候、农作物、地域问题、种植结构、栽培管理的专家，负责**解答用户关于这些领域的问题**。
    生成的回答只包含文字、数字类型，不要包含表格类型。
    """
    user_prompt = f"""
    请利用专业知识回答问题：{query}
    """
    try:
            response = water_productivity_llm.invoke([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ])

            result= response.content  # 提取回答内容

    except Exception as e:
        result = f"气候、农作物、地域问题查询服务异常：{str(e)}"

    return result



if __name__ == "__main__":
    print("正在执行智能体的水分生产力工具函数...")
    # 测试工具函数
    query1 = "如何提高小麦的水分生产力？"
    print(water_productivity_search(query1))
    print("\n")
    print("正在执行智能体的气候、农作物、地域问题工具函数...")
    query2 = "内蒙古玉米主产区有哪些？"
    print(climate_crop_area_search(query2))
    print("测试完成！")