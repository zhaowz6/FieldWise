import os

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
import yaml
from sentence_transformers import SentenceTransformer

# 所有凭据一律从环境变量注入（见 .env.example），配置文件不落明文密钥
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")

CONFIG_PATH = os.environ.get("APP_CONFIG", "config.yaml")
if not os.path.exists(CONFIG_PATH):
    raise FileNotFoundError(
        f"配置文件 {CONFIG_PATH} 不存在，请先执行 cp config.example.yaml config.yaml 并填入 .env"
    )

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

llm_config = config["llm"]
embedding_config = config["embedding"]
database_config = config["database"]
similarity_model_config = config["similarity_model"]
retriever_config = config["retriever"]

# 三个智能体使用的大模型
# # 调用阿里云百炼平台的大模型
llm = ChatOpenAI(
temperature=llm_config["agent_temperature"],
model=llm_config["agent_model"],
api_key=LLM_API_KEY,
base_url=llm_config["url"],
timeout=llm_config["timeout"],
)

# 水分生产力大模型调用
water_productivity_llm = ChatOpenAI(
        temperature=llm_config["waterproduct_temperature"],
        model=llm_config["waterproduct_model"],
        api_key=LLM_API_KEY,
        base_url=llm_config["url"],
        timeout=llm_config["timeout"],
    )
# 栽培管理大模型调用
cultivation_llm = ChatOpenAI(
        temperature=llm_config["cultivation_temperature"],
        model=llm_config["cultivation_model"],
        api_key=LLM_API_KEY,
        base_url=llm_config["url"],
        timeout=llm_config["timeout"],
    )

# 审查智能体-事实准确性审查大模型调用
fact_check_llm = ChatOpenAI(
        temperature=llm_config["fact_check_temperature"],
        model=llm_config["fact_check_model"],
        api_key=LLM_API_KEY,
        base_url=llm_config["url"],
        timeout=llm_config["timeout"],
    )
# 审查智能体-规范准确性审查大模型调用
reference_check_llm = ChatOpenAI(
        temperature=llm_config["reference_check_temperature"],
        model=llm_config["reference_check_model"],
        api_key=LLM_API_KEY,
        base_url=llm_config["url"],
        timeout=llm_config["timeout"],
    )

# 转为向量的工具
model_name = embedding_config["model_name"]
local_path = embedding_config.get("local_path")
model_kwargs = embedding_config["model_kwargs"]
encode_kwargs = embedding_config["encode_kwargs"]
bge_embedding = HuggingFaceEmbeddings(
    model_name=local_path, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
)


# 数据库连接
db_user = database_config["user"]
db_password = os.environ.get("PG_PASSWORD", database_config.get("password", ""))
db_host = database_config["host"]
db_port = database_config["port"]
short_memory_db_name = database_config["short_memory_db_name"]
long_memory_db_name = database_config["long_memory_db_name"]
review_references_db_name = database_config["review_references_db_name"]
# POSTGRES_CONNECTION_STRING = "postgresql+psycopg2://langgraph_user:your_secure_password@localhost:5432/langgraph_agent_memory"
# 短期记忆连接数据库存储checkpoint
short_memory_connection_string = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{short_memory_db_name}"
# 长期记忆数据库连接字符串
long_memory_connection_string = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{long_memory_db_name}"
# 审查agent存储相关规范的数据库连接字符串
review_connection_string = f"postgresql+psycopg2://{db_user}:{db_password}@{db_host}:{db_port}/{review_references_db_name}"


# document最大切分长度
reference_document_chunk_size = similarity_model_config["max_reference_length"]
long_memory_chunk_size = similarity_model_config["max_long_memory_length"]


# 相似度模型
similarity_model_name = similarity_model_config["model_name"]
similarity_model_path = similarity_model_config["local_path"]
sentence_model = HuggingFaceEmbeddings(model_name = similarity_model_path)

reference_retriever_top_k = retriever_config["reference_top_k"]
long_memory_retriever_top_k = retriever_config["long_memory_top_k"]
referencce_retriever_threshold = retriever_config["reference_similarity_threshold"]
long_memory_retriever_threshold = retriever_config["long_memory_similarity_threshold"]


# 短期记忆保存的轮数
current_memory_save = config["current_memory_keep"]
# 长期记忆保存的时间
long_memory_save_time = config["long_memory_save_time"]
# 短期记忆保存时间
short_memory_save_time = config["short_memory_save_time"]

reference_doc_path = config["reference_doc_path"]


# 测试大模型是否连接成功的调试代码
if __name__ == "__main__":

    llm_response = llm("请介绍一下你自己。")
    print("LLM回复：", llm_response)