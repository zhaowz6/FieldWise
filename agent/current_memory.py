from typing import Any
from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
# 引入自定义的 State
from graph_chat.state import State 
from utils.llm_config import current_memory_save


def trim_messages(state: State) -> dict[str, Any] | None:
    """
    保留倒数n条消息
    """
    messages = state["messages"]
    keep_last_count = current_memory_save

    # 如果消息不多，不处理
    if len(messages) <= keep_last_count:
        return None 
    
    recent_messages = messages[-keep_last_count:] # 截取最后 N 条
    
    # 组合新列表
    new_messages = recent_messages

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES), # 清空旧列表
            *new_messages                          # 填入新列表
        ]
    }

if __name__ == "__main__":
    from langchain_core.messages import HumanMessage, AIMessage

    print("=" * 60)
    print("开始测试 trim_messages 消息裁剪功能")
    print(f"配置保留最后 {current_memory_save} 条消息")
    print("=" * 60)

    # 1. 构造测试状态：模拟 15 条消息（超过保留数量，会触发裁剪）
    test_messages = []
    for i in range(1, 15):
        if i % 2 == 1:
            test_messages.append(HumanMessage(content=f"用户问题 {i}", id=f"msg_{i}"))
        else:
            test_messages.append(AIMessage(content=f"助手回答 {i}", id=f"msg_{i}"))

    test_state: State = {
        "messages": test_messages,
        "thread_id": "test_001",
    }

    print(f"\n裁剪前消息总数：{len(test_state['messages'])}")
    print("前3条消息内容预览：")
    for msg in test_state["messages"][:3]:
        print(f"  - {type(msg).__name__}: {msg.content}")

    # 2. 执行裁剪函数
    result = trim_messages(test_state)

    # 3. 输出结果
    print("\n=== 函数返回结果 ===")
    print("\n现在消息数量为："+str(len(result['messages'])))
    for msg in result["messages"]:
        print(f"  - {type(msg).__name__}: {msg.content}")

    print("\n✅ 测试完成！")