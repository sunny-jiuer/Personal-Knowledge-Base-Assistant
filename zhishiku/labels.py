# 来源标签与位置文案：前端展示、检索工具返回、引用编号共用同一套格式

def format_uploaded_at(uploaded_at: str) -> str:
    """把入库时间压缩成短标识。"""
    return uploaded_at[5:19].replace('T', ' ')


def format_doc_label(filename: str, uploaded_at: str, doc_id: str) -> str:
    """文件名 + 入库时间 + 短 ID，同名但内容不同的文档也能一眼区分。"""
    parts = [filename]
    if uploaded_at:
        parts.append(format_uploaded_at(uploaded_at))
    if doc_id:
        parts.append(f'#{doc_id[:6]}')
    return ' · '.join(parts)


def format_location(source: dict) -> str:
    """把页码/片段序号转成展示文案。"""
    page_num = source.get('page_num') or 0
    chunk_no = source.get('chunk_index', 0) + 1
    if page_num:
        return f'第 {page_num} 页 · 片段 {chunk_no}'
    return f'片段 {chunk_no}'
