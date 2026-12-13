from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.prebuilt import ToolNode
from loguru import logger

def handle_tool_error(state) -> dict:
    """
    处理工具调用时发生的错误。

    参数:
        state (dict): 当前的状态字典，包含错误信息和消息列表。

    返回:
        dict: 包含错误信息的新消息列表的字典。
    """
    error = state.get("error")  # 获取错误信息
    tool_calls = state["messages"][-1].tool_calls  # 获取最后一条消息中的所有工具调用
    return {
        "messages": [
            ToolMessage(
                content=f"错误: {repr(error)}\n请修正您的错误。",
                tool_call_id=tc["id"],  # 关联到发生错误的工具调用ID
            )
            for tc in tool_calls  # 遍历所有的工具调用并生成对应的消息
        ]
    }


def create_tool_node_with_fallback(tools: list) -> dict:
    """
    创建一个带有回退机制的工具节点。当指定的工具执行失败时（例如抛出异常），将触发回退操作。

    参数:
        tools (list): 工具列表。

    返回:
        dict: 带有回退机制的工具节点。
    """
    return ToolNode(tools).with_fallbacks(
        # 使用handle_tool_error函数作为回退处理
        [RunnableLambda(handle_tool_error)], exception_key="error"
    )


def _print_event(event: dict, _printed: set):
    """
    打印事件信息，特别是对话状态和消息内容。如果消息内容过长，会进行截断处理以保证输出的可读性。

    参数:
        event (dict): 事件字典，包含对话状态和消息。
        _printed (set): 已打印消息的集合，用于避免重复打印。
    """
    current_state = event.get("dialog_state")
    if current_state:
       logger.info("当前处于: {}", current_state[-1])  # 输出当前的对话状态
    message = event.get("messages")
    logger.info("事件消息: {}", message)  # 输出事件中的消息内容，便于调试和查看消息结构
    if message:
        if isinstance(message, list):
            message = message[-1]  # 如果消息是列表，则取最后一个
        if message.id not in _printed:
            msg_repr = message.pretty_repr(html=True)
            logger.info("消息表示形式: {}", msg_repr)  # 输出消息的表示形式
            _printed.add(message.id)  # 将消息ID添加到已打印集合中
            return message
    return None


