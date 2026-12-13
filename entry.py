import json
from pathlib import Path
from graph_chat.chat_graph import Processor
from references_doc.db4doc import DocProcessor
from db_memory.delete_short_memory import delete_short_memory
from db_memory.delete_long_memory import delete_long_memory
from utils.llm_config import reference_doc_path

def open_json(json_file:str) -> list:
    existing_data = []
    with open(json_file, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)
    return existing_data


def main(processor,docprocessor):
    project_dir = Path(__file__).resolve().parent
    input_file_path = project_dir / 'input.json'
    output_file_path = project_dir / 'output.json'

    # 初始化！防止未定义报错（最关键修复）
    complete_record = {"status": "1", "result": "未知任务"}

    with open(input_file_path, 'r', encoding='utf-8') as f:
        data_loaded = json.load(f)
        task_id = data_loaded["task_id"]
        if task_id == "0":
            user_id = data_loaded["user_id"]
            user_input = data_loaded["user_input"]
        if task_id == "1":
            doc_id = data_loaded["doc_id"]
            if doc_id == "0":
                input_path = data_loaded["input_path"]
                file_name = data_loaded["file_name"]
            if doc_id == "1":
                file_name = data_loaded["file_name"]

    # 如果task_id为0，执行多智能问答任务，并将结果写入output.json
    if task_id == "0":
        result = processor.process(user_input, user_id)
        complete_record = {
            "user_id": data_loaded["user_id"],
            "user_input": data_loaded["user_input"],
            "result": result  # 新增结果字段
        }

    # 如果task_id为1，执行规范文件的 添加、删除、查询操作，并将结果写入output.json
    if task_id == "1":
        # doc_id = 0 表示添加规范文档
        if doc_id == "0":
            status, result = docprocessor.insert_markdown(file_name, input_path)
            existing_files = open_json(reference_doc_path)
            complete_record = {
                "status": status,
                "doc_id": data_loaded["doc_id"],
                "input_path": data_loaded["input_path"],
                "file_name": data_loaded["file_name"],
                "result": result,  # 结果字段
                "existing_files": existing_files  # 返回当前所有已保存的文件名列表  
            }
        # doc_id = 1 表示删除规范文档
        if doc_id == "1":
            status, result = docprocessor.delete_markdown(file_name)
            existing_files = open_json(reference_doc_path)
            complete_record = {
                "status": status,
                "doc_id": data_loaded["doc_id"],
                "file_name": data_loaded["file_name"],
                "result": result,  # 结果字段
                "existing_files": existing_files  # 返回当前所有已保存的文件名列表  
            }
        # doc_id = 2 表示查询当前已经存入规范文档
        if doc_id == "2":
            result = docprocessor.open_json(reference_doc_path)
            complete_record = {
                "doc_id": data_loaded["doc_id"],
                "result": result  
            }
        # 使用 'w' 模式会覆盖原文件，生成一份包含完整信息的新文件
    
    # 执行删除长期记忆的sql命令
    if task_id == "3":
        status, result = delete_long_memory()
        complete_record = {
            "status": status,
            "result": result  # 新增结果字段
        }
    
    # 执行删除短期记忆的sql命令
    if task_id == "4":
        status, result = delete_short_memory()
        complete_record = {
            "status": status,
            "result": result  # 新增结果字段
        }


    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(complete_record, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    processor = Processor()
    docprocessor = DocProcessor()
    main(processor,docprocessor)
