# 检索问答：Assistant 编排 + 自定义检索工具，流式产出回答增量
from functools import lru_cache
from typing import Iterator

from qwen_agent.agents import Assistant
from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import Message

from zhishiku.config import HISTORY_MESSAGES
from zhishiku.prompts import QA_SYSTEM_PROMPT
from zhishiku.retriever import KnowledgeSearchTool


@lru_cache(maxsize=4)
def _chat_llm(model: str):
    """按模型名复用对话模型实例。"""
    return get_chat_model({'model': model})


def answer_stream(
    question: str,
    history: list[dict],
    model: str,
    top_k: int,
    state: dict,
) -> Iterator[str]:
    """流式生成回答增量。

    state 由调用方传入并按引用顺序回填：
    - sources：本次工具检索到的片段，顺序即 [1]、[2] 的编号顺序
    - tool_called：本次是否真的调用了检索工具
    - query：工具实际收到的检索词，用于观察模型是否改写了问题
    """

    def record_results(query: str, results: list[dict]) -> None:
        state['tool_called'] = True
        state['query'] = query
        state['sources'] = results

    tool = KnowledgeSearchTool(top_k=top_k, on_results=record_results)
    # 不传 files，也不使用内置 retrieval/search：知识检索只走上面的自定义工具
    agent = Assistant(llm=_chat_llm(model), system_message=QA_SYSTEM_PROMPT, function_list=[tool])

    messages = [
        Message(role=item['role'], content=item['content'])
        for item in history[-HISTORY_MESSAGES:]
    ]
    messages.append(Message(role='user', content=question))

    previous = ''
    for response in agent.run(messages=messages):
        last = response[-1]
        # 工具结果帧不进入正文；下一段回答从空串重新累计
        if last.role != 'assistant':
            previous = ''
            continue
        if not isinstance(last.content, str):
            continue
        # 每帧是累积文本，取相对上一帧的增量
        if last.content.startswith(previous):
            delta = last.content[len(previous):]
        else:
            delta = last.content
        previous = last.content
        if delta:
            yield delta
