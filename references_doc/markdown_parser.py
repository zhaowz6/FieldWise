from typing import List
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document
from utils.llm_config import reference_document_chunk_size,sentence_model

class MarkdownParser:
    """
    专门负责markdown文件的解析和切片
    """
    # 语义分割，将文本片段转化为高维向量，通过对比这些向量相似度，判断文本是否属于同一个语义单元
    # breakpoint_threshold_type分割阈值类型，以百分位数进行分割，可通过breakpoint_threshold参数调整
    def __init__(self):
        self.text_splitter = SemanticChunker(
            sentence_model, breakpoint_threshold_type="percentile"
        )

    # 对文档列表中的每个文档进行检查，如果文档内容超过500字符，使用SemanticChunker进行语义分割
    def text_chunker(self, datas: List[Document]) -> List[Document]:
        new_docs = []
        for d in datas:
            if len(d.page_content) > reference_document_chunk_size:  # 内容超出了阈值，则按照语义再切割
                new_docs.extend(self.text_splitter.split_documents([d]))
                continue
            new_docs.append(d)
        return new_docs

    # 将markdown文件解析为结构化document对象列表，解析-》合并-》语义分割
    def parse_markdown_to_documents(self, md_file: str, encoding='utf-8') -> List[Document]:
        documents = self.parse_markdown(md_file)

        # print(f'文件解析后的docs长度: {len(documents)}')

        merged_documents = self.merge_title_content(documents)

        # print(f'文件合并后的长度: {len(merged_documents)}')# 8

        chunk_documents = self.text_chunker(merged_documents)

        # print(f'语义切割后的长度: {len(chunk_documents)}') # 8
        return chunk_documents

    # UnstructuredMarkdownLoader(...)：调用 LangChain 框架中的 Markdown 文件加载器类，创建实例（构造方法调用）
    def parse_markdown(self, md_file: str) -> List[Document]:
        # mode按元素类型拆分解析，每个独立元素都会生成一个Document对象，默认single,生成一个Document对象，包含上述内容
        # strategy快速解析策略
        loader = UnstructuredMarkdownLoader(
            file_path=md_file,
            mode='elements',
            strategy='fast'
        )
        docs = []
        # 调用加载器的「惰性加载方法」，逐行 / 逐块加载文件内容（而非一次性加载全部内容，节省内存，适合大文件）；
        for doc in loader.lazy_load():
            docs.append(doc)

        return docs

    # 处理markdown文档解析后的元素，将标题与其相关内容合并，构建文档的层次结构
    # 1. 移除文档元数据中的 'languages' 字段（根据需要）
    # 2. 处理三种类型的文档元素：独立的叙述文本 ( NarrativeText 且无 parent_id ，即单独成段，无父元素)；标题 ( Title )；标题下的内容 (有 parent_id 的非标题内容)
    # 3. 构建标题的层级关系 (使用 -> 连接)
    # 4. 将内容合并到对应的标题下
    # 5. 最终返回合并后的文档列表
    def merge_title_content(self, datas: List[Document]) -> List[Document]:
        merged_data = []
        parent_dict = {}  # 是一个字典，保存所有的父document， key为当前父document的ID
        for document in datas:
            metadata = document.metadata
            if 'languages' in metadata:
                metadata.pop('languages')

            parent_id = metadata.get('parent_id', None)
            category = metadata.get('category', None)
            element_id = metadata.get('element_id', None)

            # if category == 'NarrativeText' and parent_id is None:  # 是否为：内容document
            if category == 'UncategorizedText' and parent_id is None:  # 是否为：内容document
                merged_data.append(document)
            if category == 'Title':
                document.metadata['title'] = document.page_content
                if parent_id in parent_dict:
                    document.page_content = parent_dict[parent_id].page_content + ' -> ' + document.page_content
                parent_dict[element_id] = document
            if category != 'Title' and parent_id:
                parent_dict[parent_id].page_content = parent_dict[parent_id].page_content + ' ' + document.page_content
                parent_dict[parent_id].metadata['category'] = 'content'
        # 处理字典
        if parent_dict is not None:
            merged_data.extend(parent_dict.values())
        return merged_data


if __name__ == '__main__':
    print("markdown解析测试开始")
    file_path = "references_doc/markdown/sample_01.md"
    parser = MarkdownParser()
    docs = parser.parse_markdown_to_documents(file_path)
    for item in docs:
        print(f"元数据: {item.metadata}")
        print(f"标题: {item.metadata.get('title', None)}")
        print(f"doc的内容: {item.page_content}\n")
        print("------" * 10)
    print("markdown解析测试结束")


