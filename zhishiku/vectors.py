# 向量化与 ChromaDB 存取
import dashscope
import chromadb
from chromadb.config import Settings

from zhishiku.chunking import Chunk
from zhishiku.config import (
    CHROMA_DIR,
    EMBED_BATCH_SIZE,
    EMBED_DIM,
    EMBED_MODEL,
)

COLLECTION_NAME = 'zhishiku_chunks'

_client = None


def get_collection():
    """获取（或创建）本地持久化集合。"""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
    return _client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={'hnsw:space': 'cosine'},
    )


def embed_texts(texts: list[str], text_type: str) -> list[list[float]]:
    """调用 text-embedding-v4，按官方批量上限分批，并按 text_index 还原顺序。"""
    if not texts:
        return []
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = dashscope.TextEmbedding.call(
            model=EMBED_MODEL,
            input=batch,
            dimension=EMBED_DIM,
            text_type=text_type,
        )
        if response.status_code != 200:
            raise RuntimeError(f'Embedding 调用失败：{response.code} {response.message}')
        items = sorted(response.output['embeddings'], key=lambda item: item['text_index'])
        vectors.extend(item['embedding'] for item in items)
    return vectors


def add_chunks(doc_id: str, filename: str, chunks: list[Chunk], uploaded_at: str) -> None:
    """切块向量化后写入 ChromaDB。"""
    if not chunks:
        return
    embeddings = embed_texts([chunk.text for chunk in chunks], text_type='document')
    get_collection().add(
        ids=[f'{doc_id}:{chunk.index}' for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk.text for chunk in chunks],
        metadatas=[{
            'doc_id': doc_id,
            'filename': filename,
            'page_num': chunk.page_num,
            'chunk_index': chunk.index,
            'uploaded_at': uploaded_at,
        } for chunk in chunks],
    )


def delete_chunks(doc_id: str) -> None:
    get_collection().delete(where={'doc_id': doc_id})


def query_chunks(question: str, top_k: int) -> list[dict]:
    """向量检索，返回按相似度降序的片段。"""
    collection = get_collection()
    if collection.count() == 0:
        return []
    query_vector = embed_texts([question], text_type='query')[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=['documents', 'metadatas', 'distances'],
    )
    items = []
    for text, metadata, distance in zip(
        result['documents'][0], result['metadatas'][0], result['distances'][0]
    ):
        items.append({
            'text': text,
            'doc_id': metadata['doc_id'],
            'filename': metadata['filename'],
            'page_num': metadata['page_num'],
            'chunk_index': metadata['chunk_index'],
            'uploaded_at': metadata.get('uploaded_at', ''),
            'score': round(1 - distance, 4),
        })
    return items
