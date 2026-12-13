import os

# 代码内配置 LangSmith，调试时可以使用查看智能体执行过程
# 注意：生产环境请勿启用，代码调试时使用
# os.environ["LANGSMITH_TRACING"] = "true"
# os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"
# os.environ["LANGSMITH_API_KEY"] = "***" #"**********************"

# 设置脚本路径
import sys
from pathlib import Path
# 把项目根目录加入 sys.path
# 脚本在graph_chat目录下，所以父目录就是根目录
sys.path.append(str(Path(__file__).parent.parent))


from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.postgres import PostgresSaver
import json
from agent.assistant import Assistant, assistant_runnable, primary_assistant_tools
from agent.base_data_model import ExecutionAssistant, ReviewAssistant
from graph_chat.build_child_graph import build_execution_graph,build_review_graph
from utils.draw_png import draw_graph
from graph_chat.state import State
from tools.tools_handler import create_tool_node_with_fallback, _print_event
from agent.current_memory import trim_messages
from agent.long_memory import LongMemorySaver
from utils.llm_config import short_memory_connection_string
from loguru import logger
from psycopg_pool import ConnectionPool

class Processor:
    def __init__(self):
        try:
            logger.add('logs/assistant_{time:YYYY-MM-DD_HH-mm-ss}.log',
                       format="<green>{time:YYYY-MM-DD HH:mm:ss:SSS}</green> | "
                             "<cyan>{module}</cyan>.<cyan>{function}</cyan>"
                             "<cyan>[{line}]</cyan> | "
                             "<level>{level}[{thread.name}]</level>： "
                             "<level>{message}</level>",
                       level="INFO", rotation="1 month", encoding='utf-8', compression="tar.gz")
            self.builder = StateGraph(State)
            self.build_graph()

            # 创建连接池
            pool = ConnectionPool(short_memory_connection_string, min_size=1, max_size=10,
                                  kwargs={"autocommit": True})
            self.memory = PostgresSaver(pool)
            self.memory.setup()        

            # # ✅ 终极正确用法：不使用 with，直接创建连接并保持打开
            # import psycopg
            # # 创建连接
            # self.conn = psycopg.connect(short_memory_connection_string)
            # # 创建 saver
            # self.memory = PostgresSaver(self.conn)
            # self.memory.setup()
            logger.info("✅ PostgresSaver 初始化成功")
            
            # 编译图
            self.graph = self.builder.compile(checkpointer=self.memory)
            # with PostgresSaver.from_conn_string(short_memory_connection_string) as memory:
            #     memory.setup() # 首次运行需要初始化表
            #     logger.info("✅ PostgresSaver 已成功初始化，数据库连接就绪。")           
            #     self.graph = self.builder.compile(checkpointer=memory)
        except Exception as e:
            logger.error(f"❌ 初始化 StateGraph 时发生错误: {e}")
            raise

    def route_primary_assistant(self, state: dict):
        """
        根据当前状态 判断路由到子助手节点。
        :param state: 当前对话状态字典
        :return: 下一步应跳转到的节点名
        """
        route = tools_condition(state)  # 判断下一步的方向
        if route == END:
            return "save_long_memory"  # 如果结束条件满足，则返回END
        tool_calls = state["messages"][-1].tool_calls  # 获取最后一条消息中的工具调用
        if tool_calls:
            if tool_calls[0]["name"] == ReviewAssistant.__name__:
                return "enter_review_assistant"  # 跳转至审查助理入口节点
            if tool_calls[0]["name"] == ExecutionAssistant.__name__:
                return "enter_execution_assistant"  # 跳转至执行助理入口节点
            return "primary_assistant_tools"  # 否则跳转至主助理工具节点
        raise ValueError("无效的路由")  # 如果没有找到合适的工具调用，抛出异常

    def build_graph(self):
        try:
            logger.info("开始构建流程图...")
            # 添加主助理
            self.builder.add_node('primary_assistant', Assistant(assistant_runnable))
            self.builder.add_node(
                "primary_assistant_tools", create_tool_node_with_fallback(primary_assistant_tools)  # 主助理工具节点，包含各种工具
            )
            # 添加短期记忆修剪节点
            self.builder.add_node('trim_memory', trim_messages)

            self.builder.add_edge(START, 'trim_memory')  # 主助理输出后先修剪记忆
            self.builder.add_edge('trim_memory', 'primary_assistant')

            # 添加 四个业务助理 的 子工作流
            self.builder = build_execution_graph(self.builder)
            self.builder = build_review_graph(self.builder)
            self.builder.add_node("save_long_memory", LongMemorySaver())  # 长期记忆修剪节点
            self.builder.add_conditional_edges(
                'primary_assistant',
                self.route_primary_assistant,
                [
                    "enter_execution_assistant",  # 执行 子助手的入口节点
                    "enter_review_assistant",   # 审查 子助手的入口节点
                    "primary_assistant_tools",  # 主助手的工具
                    "save_long_memory",
                ]
            )

            self.builder.add_edge('primary_assistant_tools', 'primary_assistant')
            self.builder.add_edge("save_long_memory", END)  # 长期记忆修剪完成后结束
        except Exception as e:
            logger.error(f"❌ 构建图时发生错误: {e}")


    def process(self, input, user_id):
        try:
            config = {
                "recursion_limit": 50,
                "configurable": {
                    "thread_id": user_id,
                }
            }
            _printed = set()  # set集合，避免重复打印

            # 画出多智能体架构图,代码调试时使用，生成环境勿使用，可画出图结构
            # draw_graph(graph, 'graph.png')
            question = input
            events = self.graph.stream({"messages": ("user", question)}, config, stream_mode="values")
            for event in events:
                result = _print_event(event, _printed)
            return result.content
        except Exception as e:
            logger.error(f"❌ 处理输入时发生错误: {e}")
            return "很抱歉，处理您的请求时发生了错误。请稍后再试。"
    

if __name__ == "__main__":

    print("问答测试开始")
    user_input = "河北小麦的水分生产力是多少？"
    user_id = "000"
    processor = Processor()
    result = processor.process(user_input, user_id)
    print(result)
    print("测试结束！")


