# 全局配置：路径、模型名与检索参数
import os
from pathlib import Path

# 项目根目录（zhishiku 包的上一级）
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv('KB_DATA_DIR', BASE_DIR / 'data'))
UPLOAD_DIR = DATA_DIR / 'uploads'
CHROMA_DIR = DATA_DIR / 'chroma'
OCR_CACHE_DIR = DATA_DIR / 'ocr_cache'
DB_PATH = DATA_DIR / 'zhishiku.sqlite'

# 百炼模型
CHAT_MODEL_DEFAULT = os.getenv('KB_CHAT_MODEL', 'qwen-plus')
CHAT_MODEL_OPTIONS = ['qwen-plus', 'qwen-max']
OCR_MODEL = 'qwen-vl-ocr-2025-11-20'
EMBED_MODEL = 'text-embedding-v4'
EMBED_DIM = 1024
EMBED_BATCH_SIZE = 10  # text-embedding-v4 单次请求的批量上限

# 文档解析
PDF_OCR_MIN_CHARS = 30  # 文本层少于该字符数的页面走 OCR
PDF_RENDER_SCALE = 2.0

# 切块与检索
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 4
MAX_TOP_K = 10

# 问答时携带的历史消息条数（一问一答算两条）
HISTORY_MESSAGES = 6

SUPPORTED_EXTENSIONS = ['.txt', '.md', '.pdf', '.png', '.jpg', '.jpeg']


def ensure_dirs() -> None:
    """确保数据目录存在。"""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def require_api_key() -> None:
    """启动时检查环境变量，缺失时直接给出明确错误。"""
    if not os.getenv('DASHSCOPE_API_KEY'):
        raise RuntimeError('未检测到环境变量 DASHSCOPE_API_KEY，请先配置百炼 API Key。')
