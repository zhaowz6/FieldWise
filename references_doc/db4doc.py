from references_doc.markdown_parser import MarkdownParser
from references_doc.doc_save_db import save_long_memory
from loguru import logger
import json
from langchain_community.utilities import SQLDatabase
from utils.llm_config import review_connection_string,reference_doc_path

class DocProcessor:
    def __init__(self):
        try:
            logger.add('logs/doc_{time:YYYY-MM-DD_HH-mm-ss}.log',
                       format="<green>{time:YYYY-MM-DD HH:mm:ss:SSS}</green> | "
                             "<cyan>{module}</cyan>.<cyan>{function}</cyan>"
                             "<cyan>[{line}]</cyan> | "
                             "<level>{level}[{thread.name}]</level>： "
                             "<level>{message}</level>",
                       level="INFO", rotation="1 month", encoding='utf-8', compression="tar.gz")
            self.mdparser = MarkdownParser()
        except Exception as e:
            logger.error(f"❌ 初始化时发生错误: {e}")
    
    def open_json(self, json_file:str) -> list:
        try:
            existing_data = []
            with open(json_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
            return existing_data
        except Exception as e:
            logger.error(f"❌ 读取 JSON 文件时发生错误: {e}")
            return []

    def write_json(self, json_file:str, data:list) -> None:
        try:
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            logger.error(f"❌ 写入 JSON 文件时发生错误: {e}")

    def insert_markdown(self, file_name:str, md_file_path:str) -> tuple:
        try:
            existing_files = self.open_json(reference_doc_path)
            # 解析文件名，检查是否已存在同名文件
            if file_name in existing_files:
                logger.warning(f"文件 {file_name} 已存在，跳过处理")
                return "1","文件已存在，上传失败"
            # 解析为document对象
            
            docs = self.mdparser.parse_markdown_to_documents(md_file_path)
            # 提取文件名集合
            filename_set = set()
            filename_set = {doc.metadata.get('filename') for doc in docs}
            # 将已经保存的文件名写入existing_files.json，方便后续检查重复
            new_filenames = list(filename_set)
            merged_data = self.open_json(reference_doc_path) + new_filenames
            self.write_json(reference_doc_path, merged_data)
            # 将文档对象存入数据库
            save_long_memory(docs)
            return "0","处理完成，文档已保存到数据库"
        except Exception as e:
            return "1","处理失败，错误信息：" + str(e)

    def delete_markdown(self, filename:str) -> tuple:
        try:
            db = SQLDatabase.from_uri(review_connection_string)

            # 3. 执行 SQL 语句,删除对应文件
            sql_command = f"DELETE FROM langchain_pg_embedding WHERE cmetadata->>'filename' = '{filename}';"
            try:
                existing_files = self.open_json(reference_doc_path)
                if filename in existing_files:
                    # run 方法返回字符串格式的结果
                    result_str = db.run(sql_command)
                    # 删除完成之后，还需要更新 existing_files.json 中的文件名列表，去掉被删除的文件名
                    existing_files.remove(filename)
                    self.write_json(reference_doc_path, existing_files)
                    if result_str == '':
                        return "0","执行成功"
                    return "1","执行失败:" + result_str
                else:
                    return "1",f"文件名 {filename} 不在 {reference_doc_path} 中，无法删除"


            except Exception as e:
                return "1", "执行出错:" + str(e)
        except Exception as e:
            return "1", "数据库连接出错:" + str(e)
        
# 测试时使用
if __name__ == "__main__":
    print("正在测试规范文档的添加、删除功能...")
    doc_processor = DocProcessor()
    # 测试添加文档
    result = doc_processor.insert_markdown(
        "sample_01.md", "references_doc/markdown/sample_01.md"
    )
    print(result)
    print("测试添加完成。")
    # 测试删除文档
    delete_result = doc_processor.delete_markdown("sample_01.md")
    print(delete_result)
    print("测试删除完成。")
    print("测试完成。")