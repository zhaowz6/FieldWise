from langchain_core.messages import ToolMessage
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition
from agent.assistant import Assistant
from graph_chat.entry_node import create_entry_node
from tools.tools_handler import create_tool_node_with_fallback
from agent.agent_runnable import execution_runnable,execution_tools, review_runnable, review_tools


def build_execution_graph(builder: StateGraph) -> StateGraph:

    builder.add_node(
        "enter_execution_assistant",
        create_entry_node("Execution Assistant", "execution_agent"),  # 创建入口节点，指定助理名称和新对话状态
    )
    builder.add_node("execution_agent", Assistant(execution_runnable)) 
    builder.add_edge("enter_execution_assistant", "execution_agent") 


    builder.add_node(
        "execution_tools",
        create_tool_node_with_fallback(execution_tools), 
    )

    def route_execution(state: dict):
        """
        根据当前状态路由更新流程。

        :param state: 当前对话状态字典
        :return: 下一步应跳转到的节点名
        """
        route = tools_condition(state)  # 判断下一步的方向
        if route == END:
            return "leave_skill" 
        return "execution_tools"

    builder.add_edge("execution_tools", "execution_agent")
   

    # 根据条件路由航班更新流程
    builder.add_conditional_edges(
        "execution_agent",
        route_execution,
        ["execution_tools", "leave_skill"],
    )

    # 此节点将用于所有子助理的退出
    def pop_dialog_state(state: dict) -> dict:
        """
        弹出对话栈并返回主助理。
        这使得完整的图可以明确跟踪对话流，并根据需要委托控制给特定的子图。
        :param state: 当前对话状态字典
        :return: 包含新的对话状态和消息的字典
        """
        messages = []
        if state["messages"][-1].tool_calls:
            # 注意：目前不处理LLM同时执行多个工具调用的情况
            messages.append(
                ToolMessage(
                    content="正在恢复与主助理的对话。请回顾之前的对话并根据需要协助用户。",
                    tool_call_id=state["messages"][-1].tool_calls[0]["id"],
                )
            )
        return {
            "dialog_state": "pop",  # 更新对话状态为弹出
            "messages": messages,  # 返回消息列表
        }

    # 添加退出技能节点，并连接回主助理
    builder.add_node("leave_skill", pop_dialog_state)
    builder.add_edge("leave_skill", "primary_assistant")
    return builder


def build_review_graph(builder: StateGraph) -> StateGraph:
    
    builder.add_node(
        "enter_review_assistant",
        create_entry_node("Review Assistant", "review_agent"),  
    )
    builder.add_node("review_agent", Assistant(review_runnable))  
    builder.add_edge("enter_review_assistant", "review_agent")  


    builder.add_node(
        "review_tools",
        create_tool_node_with_fallback(review_tools), 
    )

    def route_review(state: dict):
        """
        根据当前状态路由流程。

        :param state: 当前对话状态字典
        :return: 下一步应跳转到的节点名
        """
        route = tools_condition(state)  # 判断下一步的方向
        if route == END:
            return "leave_skill"   
        return "review_tools" 

   
    builder.add_edge("review_tools", "review_agent")
   

    builder.add_conditional_edges(
        "review_agent",
        route_review,
        [
            "review_tools",
            "leave_skill",
        ],
    )
    return builder


