# 文档解析：txt/md 直接读取；PDF 文本层优先、扫描页走 OCR；图片直接 OCR
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pymupdf
from qwen_agent.llm import get_chat_model
from qwen_agent.llm.schema import ContentItem, Message
from qwen_agent.utils.utils import extract_text_from_message

from zhishiku.config import (
    OCR_CACHE_DIR,
    OCR_MODEL,
    PDF_OCR_MIN_CHARS,
    PDF_RENDER_SCALE,
)
from zhishiku.prompts import OCR_PROMPT


@dataclass
class Page:
    page_num: int  # 0 表示该文档没有固定页码（txt/md/图片）
    text: str


@dataclass
class ParsedDocument:
    pages: list[Page]
    parser: str


@lru_cache(maxsize=1)
def _ocr_llm():
    """OCR 模型实例复用，避免每次上传都重新初始化。"""
    return get_chat_model({'model': OCR_MODEL})


def _ocr_cache_path(file_hash: str, page_num: int) -> Path:
    """OCR 结果按「文件 SHA-256 + 页码」缓存，重跑时从已成功页继续。"""
    return OCR_CACHE_DIR / f'{file_hash}_p{page_num}.txt'


def ocr_image(image_path: str | Path, file_hash: str, page_num: int) -> str:
    """提取图片文字；同一文件同一页已有缓存时直接复用，不再调用模型。"""
    cache_path = _ocr_cache_path(file_hash, page_num)
    if cache_path.exists():
        return cache_path.read_text(encoding='utf-8')
    message = Message(
        role='user',
        content=[
            ContentItem(image=str(image_path)),
            ContentItem(text=OCR_PROMPT),
        ],
    )
    responses = _ocr_llm().chat(messages=[message], stream=False)
    text = extract_text_from_message(responses[0], add_upload_info=False)
    cache_path.write_text(text, encoding='utf-8')
    return text


def parse_document(path: str | Path, file_hash: str) -> ParsedDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in ('.txt', '.md'):
        text = path.read_text(encoding='utf-8-sig').strip()
        parser = 'TXT' if suffix == '.txt' else 'Markdown'
        return ParsedDocument(pages=[Page(page_num=0, text=text)], parser=parser)
    if suffix == '.pdf':
        return _parse_pdf(path, file_hash)
    if suffix in ('.png', '.jpg', '.jpeg'):
        text = ocr_image(path, file_hash, 0).strip()
        return ParsedDocument(pages=[Page(page_num=0, text=text)], parser='图片 OCR')
    raise ValueError(f'不支持的文件类型：{suffix}')


def _parse_pdf(path: Path, file_hash: str) -> ParsedDocument:
    pages: list[Page] = []
    ocr_pages = 0
    with pymupdf.open(path) as pdf:
        with tempfile.TemporaryDirectory(prefix='kb_ocr_') as tmp_dir:
            for index, pdf_page in enumerate(pdf):
                page_num = index + 1
                text = pdf_page.get_text('text').strip()
                if len(text) < PDF_OCR_MIN_CHARS:
                    # 扫描页没有可用文本层，渲染成图片后交给 OCR 模型
                    image_path = Path(tmp_dir) / f'page_{page_num}.png'
                    pixmap = pdf_page.get_pixmap(
                        matrix=pymupdf.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE), alpha=False
                    )
                    pixmap.save(image_path)
                    try:
                        text = ocr_image(image_path, file_hash, page_num).strip()
                    except Exception as exc:
                        raise RuntimeError(f'PDF 第 {page_num} 页 OCR 失败：{exc}') from exc
                    ocr_pages += 1
                pages.append(Page(page_num=page_num, text=text))
    if ocr_pages:
        parser = f'PDF（OCR {ocr_pages}/{len(pages)} 页）'
    else:
        parser = 'PDF（文本层）'
    return ParsedDocument(pages=pages, parser=parser)
