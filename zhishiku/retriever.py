# 检索工具：把 zhishiku.vectors.query_chunks 包成 qwen-agent 可调用的 BaseTool
from typing import Callable

from qwen_agent.tools import BaseTool

from zhishiku.labels import format_doc_label, format_location
from zhishiku.prompts import (
    ZHISHIKU_SEARCH_DESCRIPTION,
    ZHISHIKU_SEARCH_FOOTER,
    ZHISHIKU_SEARCH_QUERY_DESCRIPTION,
)
from zhishiku.vectors import query_chunks


class KnowledgeSearchTool(BaseTool):
    """知识库检索工具。返回带 [1] 递增编号的材料文本，顺序即检索相似度顺序。"""

    name = 'zhishiku_search'
    description = ZHISHIKU_SEARCH_DESCRIPTION
    parameters = {
        'type': 'object',
        'properties': {
            'query': {
                'type': 'string',
                'description': ZHISHIKU_SEARCH_QUERY_DESCRIPTION,
            }
        },
        'required': ['query'],
    }

    def __init__(self, top_k: int, on_results: Callable[[str, list[dict]], None]):
        super().__init__()
        self.top_k = top_k
        # 回调把本次检索词与结果交给调用方，用于前端来源列表与查询改写观察
        self._on_results = on_results
        self.last_query = ''

    def call(self, params, **kwargs) -> str:
        """执行检索并格式化为带编号的材料文本。"""
        args = self._verify_json_format_args(params)
        query = str(args.get('query', '')).strip()
        if not query:
            raise ValueError('检索参数 query 不能为空')

        self.last_query = query
        results = query_chunks(query, self.top_k)
        self._on_results(query, results)

        if not results:
            return '知识库中没有检索到相关内容。'

        blocks = []
        for index, source in enumerate(results, start=1):
            label = format_doc_label(
                source['filename'], source.get('uploaded_at', ''), source.get('doc_id', '')
            )
            blocks.append(
                f'【材料 {index}】{label}；位置：{format_location(source)}\n{source["text"]}'
            )
        footer = ZHISHIKU_SEARCH_FOOTER.format(total=len(results))
        return '\n\n'.join(blocks) + '\n\n' + footer
