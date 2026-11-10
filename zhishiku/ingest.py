# 入库流程：保存文件 -> 解析 -> 切块 -> 向量化 -> 写元数据
import hashlib
import uuid
from datetime import datetime
from pathlib import Path

from zhishiku.chunking import chunk_pages
from zhishiku.config import SUPPORTED_EXTENSIONS, UPLOAD_DIR, ensure_dirs
from zhishiku.parsing import parse_document
from zhishiku.store import add_document, get_document_by_hash
from zhishiku.vectors import add_chunks, delete_chunks


def ingest_file(filename: str, data: bytes) -> dict:
    """处理单个上传文件，返回入库结果；内容重复时直接跳过。"""
    ensure_dirs()
    filename = Path(filename).name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f'不支持的文件类型：{suffix}')

    sha256 = hashlib.sha256(data).hexdigest()
    existing = get_document_by_hash(sha256)
    if existing:
        return {
            'skipped': True,
            'filename': existing['filename'],
            'chunk_count': existing['chunk_count'],
            'page_count': existing['page_count'],
        }

    doc_id = uuid.uuid4().hex
    stored_path = UPLOAD_DIR / f'{doc_id}{suffix}'
    stored_path.write_bytes(data)
    uploaded_at = datetime.now().isoformat(timespec='seconds')

    try:
        parsed = parse_document(stored_path, sha256)
        chunks = chunk_pages(parsed.pages)
        if not chunks:
            raise ValueError('文档中没有解析出可入库的文字内容')
        # 先写向量、再写文档记录：记录存在即代表向量完整
        add_chunks(doc_id, filename, chunks, uploaded_at)
        add_document(
            doc_id=doc_id,
            filename=filename,
            stored_path=str(stored_path),
            sha256=sha256,
            size=len(data),
            page_count=len(parsed.pages),
            chunk_count=len(chunks),
            parser=parsed.parser,
            created_at=uploaded_at,
        )
    except Exception:
        # 任一步失败都清掉本文件产生的向量与文件，避免孤立数据
        delete_chunks(doc_id)
        stored_path.unlink(missing_ok=True)
        raise

    return {
        'skipped': False,
        'doc_id': doc_id,
        'filename': filename,
        'chunk_count': len(chunks),
        'page_count': len(parsed.pages),
        'parser': parsed.parser,
    }
