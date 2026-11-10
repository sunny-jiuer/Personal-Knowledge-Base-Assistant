# 提示词加载：统一从本目录读取正文，代码只引用这里暴露的常量
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent
# 文件里分隔线之前是给人看的说明，之后才是真正送给模型的内容
_SEPARATOR = '\n---\n'


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """读取提示词正文：截取分隔线之后的部分。"""
    raw = (PROMPT_DIR / f'{name}.md').read_text(encoding='utf-8')
    if _SEPARATOR in raw:
        return raw.split(_SEPARATOR, 1)[1].strip()
    return raw.strip()


QA_SYSTEM_PROMPT = load_prompt('qa_system')
OCR_PROMPT = load_prompt('ocr')
ZHISHIKU_SEARCH_DESCRIPTION = load_prompt('zhishiku_search_description')
ZHISHIKU_SEARCH_QUERY_DESCRIPTION = load_prompt('zhishiku_search_query')
ZHISHIKU_SEARCH_FOOTER = load_prompt('zhishiku_search_footer')
