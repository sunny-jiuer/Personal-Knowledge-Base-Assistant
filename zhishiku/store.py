# SQLite 持久化：文档元数据、会话与消息
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator, Optional

from zhishiku.config import DB_PATH


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """每次操作使用独立连接，避免 Streamlit 多线程复用连接的问题。"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """建表（幂等）。"""
    with _connect() as conn:
        conn.executescript(
            '''
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                size INTEGER NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                parser TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
            '''
        )


def _now() -> str:
    return datetime.now().isoformat(timespec='seconds')


# ---------- 文档 ----------

def add_document(doc_id: str, filename: str, stored_path: str, sha256: str, size: int,
                 page_count: int, chunk_count: int, parser: str, created_at: str) -> None:
    with _connect() as conn:
        conn.execute(
            'INSERT INTO documents (id, filename, stored_path, sha256, size, page_count, chunk_count, parser, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (doc_id, filename, stored_path, sha256, size, page_count, chunk_count, parser, created_at),
        )


def list_documents() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute('SELECT * FROM documents ORDER BY created_at DESC').fetchall()
    return [dict(row) for row in rows]


def get_document_by_hash(sha256: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute('SELECT * FROM documents WHERE sha256 = ?', (sha256,)).fetchone()
    return dict(row) if row else None


def get_document(doc_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute('SELECT * FROM documents WHERE id = ?', (doc_id,)).fetchone()
    return dict(row) if row else None


def delete_document(doc_id: str) -> None:
    with _connect() as conn:
        conn.execute('DELETE FROM documents WHERE id = ?', (doc_id,))


# ---------- 会话 ----------

def create_session(title: str = '') -> str:
    session_id = uuid.uuid4().hex
    now = _now()
    with _connect() as conn:
        conn.execute(
            'INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)',
            (session_id, title, now, now),
        )
    return session_id


def list_sessions() -> list[dict]:
    with _connect() as conn:
        rows = conn.execute('SELECT * FROM sessions ORDER BY updated_at DESC').fetchall()
    return [dict(row) for row in rows]


def get_latest_session_id() -> Optional[str]:
    with _connect() as conn:
        row = conn.execute('SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1').fetchone()
    return row['id'] if row else None


def touch_session(session_id: str, title: Optional[str] = None) -> None:
    with _connect() as conn:
        if title is None:
            conn.execute('UPDATE sessions SET updated_at = ? WHERE id = ?', (_now(), session_id))
        else:
            conn.execute('UPDATE sessions SET updated_at = ?, title = ? WHERE id = ?',
                         (_now(), title, session_id))


# ---------- 消息 ----------

def add_message(session_id: str, role: str, content: str, sources: Optional[list[dict]] = None) -> None:
    sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
    with _connect() as conn:
        conn.execute(
            'INSERT INTO messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)',
            (session_id, role, content, sources_json, _now()),
        )


def list_messages(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            'SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC', (session_id,)
        ).fetchall()
    messages = []
    for row in rows:
        msg = dict(row)
        msg['sources'] = json.loads(msg['sources']) if msg['sources'] else []
        messages.append(msg)
    return messages
