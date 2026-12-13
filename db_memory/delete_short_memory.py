from langchain_community.utilities import SQLDatabase
from utils.llm_config import short_memory_connection_string,short_memory_save_time



def delete_short_memory():
    try:

        db = SQLDatabase.from_uri(short_memory_connection_string )

        # 3. 执行 SQL 语句,删除对应文件
        sql_command = f"""
    BEGIN;

    -- 1. 先删除子表 checkpoint_writes 中对应的数据
    DELETE FROM checkpoint_writes
    WHERE (thread_id, checkpoint_ns, checkpoint_id) IN (
        SELECT thread_id, checkpoint_ns, checkpoint_id
        FROM checkpoints
        WHERE (checkpoint->>'ts')::TIMESTAMP WITH TIME ZONE < (NOW() - INTERVAL '{short_memory_save_time}')
    );

    -- 2. 再删除子表 checkpoint_blobs 中对应的数据
    DELETE FROM checkpoint_blobs
    WHERE (thread_id, checkpoint_ns, channel, version) IN (
        SELECT
            c.thread_id,
            c.checkpoint_ns,
            jsonb_object_keys(c.checkpoint->'channel_versions') as channel,
            c.checkpoint->'channel_versions'->>jsonb_object_keys(c.checkpoint->'channel_versions') as version
        FROM checkpoints c
        WHERE (c.checkpoint->>'ts')::TIMESTAMP WITH TIME ZONE < (NOW() - INTERVAL '{short_memory_save_time}')
    );

    -- 3. 最后删除主表 checkpoints 的数据
    DELETE FROM checkpoints
    WHERE (checkpoint->>'ts')::TIMESTAMP WITH TIME ZONE < (NOW() - INTERVAL '{short_memory_save_time}');

    COMMIT;
    """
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
    print(f"开始测试删除短期记忆功能，删除{short_memory_save_time}前的记忆")
    result = delete_short_memory()
    print(result)