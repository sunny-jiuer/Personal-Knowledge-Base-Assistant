# 个人知识库助手

基于 qwen-agent 编排、数据全部落在本地的个人知识库问答助手：上传文件后入库切块，提问时先检索再回答，回答里的 `[n]` 角标对应可展开的来源列表。

## 核心能力

- 文件上传：支持 txt、md、pdf、png、jpg、jpeg，按内容哈希去重。
- PDF 双层解析：文本层直接取字，文字过少的页面渲染成图走 qwen-vl-ocr，OCR 结果按「文件哈希 + 页码」缓存在本地，重跑不重复调用模型。
- 切块入库：以页为边界、500 字符切块、80 字符重叠，向量写入本地持久化的 Chroma 集合 `zhishiku_chunks`。
- 带引用回答：检索结果按顺序编号，模型用 `[n]` 标注结论来源，前端按同一顺序展开原文片段与页码。
- 会话历史：会话与消息存在 SQLite（`documents` / `sessions` / `messages`），回答连同来源一起落库，可直接回看。
- 检索评测：命令行脚本复用线上检索链路，统计文件级、页级、片段级的 Recall 与 MRR。

## 目录结构

```
app.py                  Streamlit 入口：上传、文档列表、问答与会话切换
zhishiku/
  config.py             路径、模型名、切块与检索参数
  parsing.py            文档解析（txt/md 直读、PDF 文本层优先、扫描页与图片走 OCR）
  chunking.py           按页切块，保留页码与文档内片段序号
  vectors.py            embedding 请求与 Chroma 的写入、查询、删除
  store.py              SQLite 表结构与文档/会话/消息读写
  ingest.py             入库流程编排：校验 → 解析 → 切块 → 写向量 → 写元数据
  retriever.py          把 query_chunks 包装成 qwen-agent 工具 zhishiku_search
  qa.py                 组装 Assistant，流式产出回答增量并回填来源
  labels.py             来源标签与位置文案的统一格式
  prompts/              提示词与工具描述，一个文件一段，启动时统一加载
pingce/                 评测：corpus/ 自造语料、eval_cases.json 评测集、run_eval.py 脚本
data/                   运行时数据：uploads、chroma、ocr_cache、zhishiku.sqlite
2026-11-10/             历史产物目录，评测输出写在 qwen-agent-kb/outputs
```

## 启动与配置

```bash
uv run streamlit run app.py
```

环境变量：

- `DASHSCOPE_API_KEY`：必填，百炼 API Key，缺失时启动直接报错。
- `KB_DATA_DIR`：可选，数据目录，默认项目下的 `data/`。
- `KB_CHAT_MODEL`：可选，对话模型，默认 `qwen-plus`，界面里也可切到 `qwen-max`。

模型口径：对话 `qwen-plus`，OCR `qwen-vl-ocr-2025-11-20`，embedding `text-embedding-v4`（1024 维，单批 10 条）。

## 评测

```bash
uv run python pingce/run_eval.py --label 基线 --top-k 5
```

脚本会先把 `pingce/corpus` 下的语料入库（已存在的按哈希跳过），再逐条检索并统计指标，结果写到 `2026-11-10/qwen-agent-kb/outputs/`，同时输出 json 与 csv 明细。

评测集 `pingce/eval_cases.json` 的字段：

- `question`：必填，问题原文。
- `expected_files`：必填，期望命中的文件名列表，需与入库文件名完全一致；无答案题填 `[]`。
- `expected_pages`：可选，期望命中的页码，PDF 从 1 开始，txt/md/图片为 0；填了才统计页级指标。
- `expected_keywords`：可选，片段级关键词，按原文精确匹配，用于判断命中的片段里是否真有答案；填了才统计片段级指标。
- `note`：可选，说明这道题考察什么。

## 切片规则

参数取自 `zhishiku/config.py`，逻辑在 `zhishiku/chunking.py`，与「500 字 / 80 字重叠」一致。

| 参数 | 实际值 | 作用 |
| --- | --- | --- |
| `CHUNK_SIZE` | 500 字符 | 单个切块上限，以 Python 字符计，不是字节 |
| `CHUNK_OVERLAP` | 80 字符 | 换块时携带的上下文，计入下一块的 500 上限 |
| `PDF_OCR_MIN_CHARS` | 30 字符 | PDF 某页文本层少于该值就整页转 OCR |
| `PDF_RENDER_SCALE` | 2.0 | 扫描页渲染成图的倍率，仅影响 OCR 清晰度 |

切分顺序：

1. 先归一化文本：连续 3 个以上换行压成 2 个，再去掉首尾空白；空页直接跳过，不产生切块。
2. 整页不超过 500 字符：整页作为 1 块，不再做任何细分。
3. 超过 500 字符：按换行拆行，每行视为一个段落，逐行累加到缓冲区（行间换行也计入长度），累计不超过 500。
4. 某行加进去会突破 500：先把缓冲区落块，再用「上一块末尾 80 字符 + 该行」开新缓冲区，形成重叠。
5. 单行本身超过 500：走硬切，每次取 500 字符窗口；每段末尾在最后 100 字符内找切点，优先级为换行、句号、分号、感叹号、问号、`. `、`; `，命中就切在该标点之后，都没命中才在 500 字符处硬断。
6. 硬切的下一个窗口从上一段末尾回退 80 字符开始，同样带重叠；片段首尾空白会被去掉，去掉后为空的片段丢弃。
7. 尾部剩余内容直接成块，不补齐到 500，也不会为了凑整而丢弃。

不同文件类型：

- md / txt：按 UTF-8-SIG 读全文并去掉首尾空白，整篇视为一页（页码 0），只在这一页内切块。
- pdf：逐页取文本层，每页独立切块，不跨页拼接；页码从 1 开始。文本层不足 30 字符的页面渲染成图交给 qwen-vl-ocr，OCR 结果与文本层结果走完全相同的切块逻辑，页码沿用原页。
- 图片（png / jpg / jpeg）：整张图 OCR 后视为一页（页码 0），再切块。
- 任意类型解析后没有文字：0 块，入库直接报错并回滚，已写入的向量与已保存的文件都会清掉，不会留下空文档。

元数据：

- 每个切块在 Chroma 里的元数据是 `doc_id`、`filename`、`page_num`、`chunk_index`、`uploaded_at`；向量 ID 为 `{doc_id}:{chunk_index}`。
- `page_num`：PDF 从 1 开始，txt / md / 图片固定为 0。
- `chunk_index`：文档内全局序号，从 0 开始，跨页连续累加，不是页内序号。
- 文档级信息写在 SQLite 的 `documents` 表：`id`、`filename`、`stored_path`、`sha256`、`size`、`page_count`、`chunk_count`、`parser`、`created_at`；`parser` 会记录 PDF 是否走过 OCR 以及走了多少页。

边界情况：

- 短文档：不足 500 字符整篇 1 块；解析出空文本则不入库。
- 长文档：块数没有上限，只受 embedding 接口批量大小影响；一页 1000 字符左右会切成 2 到 3 块（含重叠），几百页的 PDF 大致每页至少 1 块，页数就是块数的下限。
- 重复上传：按文件内容 SHA-256 命中已有记录时直接跳过，不产生新块，也不改动原有切块与页码。
- 同名不同内容：视为两份独立文档，各自切块，同时参与检索，只能从来源标签的入库时间与短 ID 区分。

## 已知限制

- 检索层没有相似度阈值，是否拒答完全靠提示词约束模型。
- Agent 偶发不调用检索工具就直接作答，此时前端按「没有检索到」拦截，不写入历史。
- 片段级 top1 不一定命中答案片段，基线片段级 Recall@1 为 0.8（文件级与页级为 1.0）。
- 同名文件的多个版本会并存并一起参与检索，只能从来源标签的入库时间和短 ID 区分。
- 禁止浏览器翻译的补丁打在 `.venv` 里的 Streamlit 静态入口页上，重装依赖或升级 Streamlit 会被覆盖，需要重新打。
- 目录改名与标识统一已重建过索引，但历史备份 `data_backup_20261110/` 仍是旧命名，不再参与运行。
