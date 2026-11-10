# 文本切块：以页面为边界，保证每个切块都能追溯到页码
import re
from dataclasses import dataclass

from zhishiku.config import CHUNK_OVERLAP, CHUNK_SIZE
from zhishiku.parsing import Page


@dataclass
class Chunk:
    text: str
    page_num: int
    index: int  # 文档内切块序号，从 0 开始


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split_text(page.text):
            if piece.strip():
                chunks.append(Chunk(text=piece, page_num=page.page_num, index=len(chunks)))
    return chunks


def _split_text(text: str) -> list[str]:
    """先按空行/换行聚合段落，超长段落再按窗口切分。"""
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if not text:
        return []
    if len(text) <= CHUNK_SIZE:
        return [text]

    paragraphs = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    pieces: list[str] = []
    buffer = ''

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            pieces.append(buffer.strip())
        buffer = ''

    for paragraph in paragraphs:
        if len(paragraph) > CHUNK_SIZE:
            flush()
            pieces.extend(_hard_split(paragraph))
            continue
        candidate = f'{buffer}\n{paragraph}' if buffer else paragraph
        if len(candidate) <= CHUNK_SIZE:
            buffer = candidate
        else:
            flush()
            # 用上一块尾部作为重叠，跨段衔接更连贯
            tail = pieces[-1][-CHUNK_OVERLAP:] if pieces else ''
            buffer = f'{tail}\n{paragraph}'.strip() if tail else paragraph

    flush()
    return pieces


def _hard_split(text: str) -> list[str]:
    """对超长段落按字符窗口切分，尽量落在句末或换行处。"""
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + CHUNK_SIZE, length)
        if end < length:
            # 只在窗口尾部寻找边界，避免把切块切得过短
            boundary_start = start + CHUNK_SIZE - 100
            window = text[boundary_start:end]
            for sep in ('\n', '。', '；', '！', '？', '. ', '; '):
                pos = window.rfind(sep)
                if pos != -1:
                    end = boundary_start + pos + len(sep)
                    break
        pieces.append(text[start:end].strip())
        if end >= length:
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return [p for p in pieces if p]
