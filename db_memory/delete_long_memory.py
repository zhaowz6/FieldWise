from langchain_community.utilities import SQLDatabase
from utils.llm_config import long_memory_connection_string,long_memory_save_time



def delete_long_memory():
    try:
        db = SQLDatabase.from_uri(long_memory_connection_string )

        # 3. 执行 SQL 语句,删除对应文件
        sql_command = f"DELETE FROM langchain_pg_embedding WHERE (cmetadata->>'timestamp')::TIMESTAMP < (NOW() - INTERVAL '{long_memory_save_time}');;"
        try:
            # run 方法返回字符串格式的结果
            result_str = db.run(sql_command)
            if result_str == "":
                return "0","执行结果: 删除成功。"
            return "1","执行结果: " + result_str

        except Exception as e:
            return "1","执行出错: " + str(e)
    except Exception as e:
        return "1","数据库连接出错: " + str(e)

# 测试时使用
if __name__ == "__main__":
    print(f"开始测试删除长期记忆功能，删除前{long_memory_save_time}的记忆")
    result = delete_long_memory()
    print(result)