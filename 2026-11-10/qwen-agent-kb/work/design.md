# 个人知识库助手 - 第一阶段设计说明

## 技术选型（按实际安装版本核对）

- qwen-agent 0.0.34
  - `qwen_agent.llm.get_chat_model`：对话模型与 OCR 模型统一入口
  - `qwen_agent.llm.schema.Message`：构造对话消息
  - 未使用 qwen-agent 内置的 `SimpleDocParser` 与检索工具：内置检索基于 BM25，且切块不保留页码，无法满足“Embedding 检索 + 页码引用”的目标，因此解析、切块与检索自行实现
- 百炼模型
  - 对话：`qwen-plus`（默认），可在侧边栏切换到 `qwen-max`
  - OCR：`qwen-vl-ocr-2025-11-20`
  - Embedding：`text-embedding-v4`，1024 维，单批 10 条（官方批量上限内）
- 向量库：ChromaDB 本地持久化（`data/chroma`），cosine 距离
- 前端：Streamlit 单页
- 元数据与会话：SQLite（`data/kb.sqlite`）

## PDF 解析策略

1. 用 PyMuPDF 逐页读取文本层。
2. 单页有效文本少于 30 字符视为扫描页/图片页，将该页渲染为 PNG（2 倍缩放）后调用 `qwen-vl-ocr-2025-11-20`。
3. 有文本层的页面直接使用文本层，避免对可复制 PDF 做无意义的 OCR 调用。

OCR 提示词必须使用官方默认提示词：
`Please output only the text content from the image without any additional descriptions or formatting.`
实测中自定义“按行输出”提示词会让模型返回坐标（`cx,cy,w,h,angle`）而不是文字。

## 目录结构

```
app.py                 Streamlit 单页入口
kb/
  config.py            路径、模型名、切块与检索参数
  store.py             SQLite：文档、会话、消息
  parsing.py           txt/md/pdf/图片解析（PDF 扫描页走 OCR）
  chunking.py          按页切块，保留页码
  vectors.py           text-embedding-v4 + ChromaDB 增删查
  qa.py                检索、带出处提示词、对话模型回答
data/
  uploads/             原始文件
  chroma/              向量库
  kb.sqlite            文档与会话元数据
2026-11-10/qwen-agent-kb/work/   设计说明、模型核对日志、跑通日志
```

## 引用与问答

- 检索返回 top-k 片段，按 1..k 编号写入提示词。
- 系统提示要求：只能依据材料回答；结论后用 `[1][2]` 标注；材料不足时明确说“材料中没有找到相关信息”。
- 来源结构：文件名 + 页码/片段序号 + 相似度 + 原文摘录。
  - PDF：`第 N 页 · 片段 M`
  - txt/md/图片：`片段 M`

## 持久化

- `documents`：文件元信息、页数、切块数、解析方式
- `sessions` / `messages`：会话与消息，助手消息内保存引用来源 JSON
- 重启后通过侧边栏会话下拉框继续查看历史

## 后续阶段预留

- 检索评测：`vectors.query` 返回分数与元数据，可直接接入 recall@k 计算
- 多知识库：Chroma collection 名与 `documents` 表增加 `kb_id` 即可
- 更完善的会话管理：当前已有 sessions/messages 表，可加重命名、删除、导出
