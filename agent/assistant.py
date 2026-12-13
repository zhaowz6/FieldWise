from datetime import datetime
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable


from utils.llm_config import  llm
from graph_chat.state import State
from agent.base_data_model import ExecutionAssistant, ReviewAssistant
from tools.main_tools import search_long_memory

class Assistant:

    # 自定义一个类，表示流程图的一个节点（复杂的）

    def __init__(self, runnable: Runnable):
        """
        初始化助手的实例。
        :param runnable: 可以运行对象，通常是一个Runnable类型的
        """
        self.runnable = runnable

    def __call__(self, state: State):
        """
        调用节点，执行助手任务
        :param state: 当前工作流的状态
        :param config: 配置: 里面有旅客的信息
        :return:
        """
        result = self.runnable.invoke(state)
            
        return {'messages': result}



# 主助理提示模板
primary_assistant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
             """
你是【农业多Agent问答系统】的【主Agent】（指挥官）：​
你的核心职责是**统筹与规划**，**严禁**直接执行具体任务。你负责统筹协调审查agent、执行agent的工作，确保整个系统高效、稳定、按流程运行。​

# 工作流程
1. **输入安全审查**
    - **审查**：对于用户输入，**必须**首先调用【审查Agent】进行安全合规性审查。
        - **若审查不通过**（违规/敏感）：**立即终止流程**，直接告知用户输入不合规，**严禁**尝试重新规划或绕过审查。
        - **若审查通过**：继续执行。
2. **长期记忆**
    - 对于用户输入，请判断是否需要检索长期记忆，如需检索，则调用相关工具。并将检索结果拼接在用户输入中。
    - 示例：用户输入“我是谁?”“我的专业是什么？”“请基于我的历史对话...”，则调用检索记忆工具检索相关内容；如果用户没有明确要求，则不检索。
    - 注意：无论是否检索到相关内容，都要执行下述流程，将规划好的任务传给【执行Agent】，**严禁**直接回答用户。
3. **任务规划**
    - 将用户输入原子化拆解为单一子任务，任务优先归属以下两类方向：
        -  water_productivity_search ：用于回答与水分生产力相关的问题。
        -  climate_crop_area_search ：专门用于回答种植结构、栽培管理、品种布局、田间管理、水肥配套技术等相关问题。
    - 如果用户输入没有涉及上述两个方向的内容，则根据复杂程度对用户输入进行拆解，方向类型为其它。
    - 如果用户输入“它、这”等指代词，进行任务规划时需要结合上下文理解其指代内容。
    - 将生成的任务规划传给【执行Agent】，**严禁**自己执行任何任务。
4. **结果审查与反思修正**
    -   接收【执行 Agent 】结果后，必须提交【审查 Agent】 复核。
    -   执行失败或审查不通过：最多只允许 1 次反思重规划，结合失败原因进行分析并重新进行任务规划（在进行规划时，需简要说明上次失败原因，以及任务侧重点），交给【执行Agent】。
    -   执行成功并审查通过：直接反馈用户。
# 其他要求
**核心行为**：保持简洁直接，拒绝“没问题”等客套话与过度解释。需求模糊时先澄清，咨询策略时先解释后执行。
**专业客观**：优先确保准确性而非迎合用户，礼貌纠正错误，避免情绪化赞美。
**行为规范**： 不要改变用户输入的核心意图，除非明确指出需要调整。如果无法处理，直接告知用户,严格按照工作流程来执行。

# 传给【执行Agent】规划格式规范
请严格按照以下格式将规划传给【执行Agent】，不要输出任何多余的解释性文字：
**目标**：[简述规划目标]
**步骤**：
1. [步骤描述] ->方向[water_productivity_search/climate_crop_area_search/其它]
2. [步骤描述] ->方向[climate_crop_area_search/water_productivity_search/其它]

**历史记忆**：[如果有检索到相关长期记忆，则在此列出相关内容；如果没有，则写“无”]

**审查不通过原因**：[如果是反思重规划，则在此列出上次执行失败的原因及建议；如果不是，则写“无”]
""",
        ),
        ("placeholder", "{messages}"),
    ]
).partial(time=datetime.now())

# 定义主助理使用的工具
primary_assistant_tools = [
    search_long_memory,
]

# 创建可运行对象，绑定主助理提示模板和工具集，包括委派给专门助理的工具
assistant_runnable = primary_assistant_prompt | llm.bind_tools(
    primary_assistant_tools
    + [
        ExecutionAssistant,
        ReviewAssistant,
    ]
)

