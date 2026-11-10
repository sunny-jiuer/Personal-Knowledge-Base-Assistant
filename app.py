# Streamlit 单页入口：左侧文档管理，右侧对话与引用来源
from pathlib import Path

import streamlit as st

from zhishiku.config import (
    CHAT_MODEL_DEFAULT,
    CHAT_MODEL_OPTIONS,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    require_api_key,
    ensure_dirs,
)
from zhishiku.ingest import ingest_file
from zhishiku.labels import format_doc_label, format_location
from zhishiku.qa import answer_stream
from zhishiku.store import (
    add_message,
    create_session,
    delete_document,
    get_latest_session_id,
    init_db,
    list_documents,
    list_messages,
    list_sessions,
    touch_session,
)
from zhishiku.vectors import delete_chunks, get_collection

st.set_page_config(page_title='个人知识库助手', page_icon='📚', layout='wide')


@st.cache_resource
def bootstrap() -> None:
    """启动时检查环境、建目录、建表、初始化向量库。"""
    require_api_key()
    ensure_dirs()
    init_db()
    get_collection()


try:
    bootstrap()
except Exception as exc:
    st.error(f'启动失败：{exc}')
    st.stop()


def render_upload_results() -> None:
    results = st.session_state.pop('upload_results', None)
    if not results:
        return
    for kind, name, payload in results:
        if kind == 'ok':
            st.success(f'{name} 入库成功，共 {payload["chunk_count"]} 个片段')
        elif kind == 'skip':
            st.info(f'{name} 已存在（{payload["chunk_count"]} 个片段），跳过重复上传')
        else:
            st.error(f'{name} 入库失败：{payload}')


def ensure_session() -> str:
    sessions = list_sessions()
    if not sessions:
        create_session()
        sessions = list_sessions()
    ids = [item['id'] for item in sessions]
    session_id = st.session_state.get('session_id')
    if session_id not in ids:
        session_id = get_latest_session_id() or ids[0]
        st.session_state.session_id = session_id
    return session_id


# ---------------- 侧边栏：文档与会话 ----------------
with st.sidebar:
    st.header('文档库')
    uploaded_files = st.file_uploader(
        '上传文档（可多选）',
        type=['txt', 'md', 'pdf', 'png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
    )
    if st.button('上传并入库', type='primary', use_container_width=True, disabled=not uploaded_files):
        results = []
        progress = st.progress(0.0, text='准备处理…')
        for index, uploaded in enumerate(uploaded_files, start=1):
            progress.progress(
                (index - 1) / len(uploaded_files),
                text=f'正在处理 {uploaded.name}（{index}/{len(uploaded_files)}）',
            )
            try:
                result = ingest_file(uploaded.name, uploaded.getvalue())
                kind = 'skip' if result['skipped'] else 'ok'
                results.append((kind, uploaded.name, result))
            except Exception as exc:
                results.append(('error', uploaded.name, str(exc)))
        progress.progress(1.0, text='处理完成')
        st.session_state.upload_results = results
        st.rerun()

    render_upload_results()

    documents = list_documents()
    total_chunks = sum(doc['chunk_count'] for doc in documents)
    metric_left, metric_right = st.columns(2)
    metric_left.metric('已入库文档', len(documents))
    metric_right.metric('切块总数', total_chunks)

    if not documents:
        st.caption('还没有文档，先上传 .txt / .md / .pdf 或图片。')
    for doc in documents:
        with st.expander(
            f'{format_doc_label(doc["filename"], doc["created_at"], doc["id"])} · {doc["chunk_count"]} 块'
        ):
            st.caption(f'解析方式：{doc["parser"]}｜页数：{doc["page_count"]}｜{doc["size"] / 1024:.1f} KB')
            if st.button('删除', key=f'delete_{doc["id"]}'):
                st.session_state.pending_delete = doc['id']
            if st.session_state.get('pending_delete') == doc['id']:
                st.warning(f'确认删除「{doc["filename"]}」及其全部向量？')
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button('确认删除', key=f'confirm_{doc["id"]}', type='primary'):
                    delete_chunks(doc['id'])
                    delete_document(doc['id'])
                    Path(doc['stored_path']).unlink(missing_ok=True)
                    st.session_state.pop('pending_delete', None)
                    st.rerun()
                if cancel_col.button('取消', key=f'cancel_{doc["id"]}'):
                    st.session_state.pop('pending_delete', None)
                    st.rerun()

    st.divider()
    st.header('检索设置')
    top_k = st.slider('引用片段数 top-k', min_value=1, max_value=MAX_TOP_K, value=DEFAULT_TOP_K)
    default_model = CHAT_MODEL_DEFAULT if CHAT_MODEL_DEFAULT in CHAT_MODEL_OPTIONS else CHAT_MODEL_OPTIONS[0]
    chat_model = st.selectbox(
        '对话模型',
        options=CHAT_MODEL_OPTIONS,
        index=CHAT_MODEL_OPTIONS.index(default_model),
    )

    st.divider()
    st.header('会话')
    session_id = ensure_session()
    sessions = list_sessions()
    session_ids = [item['id'] for item in sessions]
    labels = {
        item['id']: f'{(item["title"] or "新会话")[:20]} · {item["created_at"][5:16].replace("T", " ")}'
        for item in sessions
    }
    selected = st.selectbox(
        '历史会话',
        options=session_ids,
        index=session_ids.index(session_id),
        format_func=lambda sid: labels[sid],
    )
    if selected != session_id:
        st.session_state.session_id = selected
        st.rerun()
    if st.button('新建会话', use_container_width=True):
        st.session_state.session_id = create_session()
        st.rerun()

# ---------------- 主区域：对话 ----------------
st.title('个人知识库助手')
st.caption('回答严格基于已入库文档，并用 [1][2] 标注来源；点击引用来源可查看原文片段。')

documents = list_documents()
history = list_messages(session_id)

if not history:
    st.info('先在左侧上传文档，然后在下方输入问题。')
for message in history:
    with st.chat_message(message['role']):
        st.markdown(message['content'])
        if message['role'] == 'assistant' and message['sources']:
            with st.expander(f'引用来源（{len(message["sources"])}）'):
                for number, source in enumerate(message['sources'], start=1):
                    label = format_doc_label(
                        source['filename'], source.get('uploaded_at', ''), source.get('doc_id', '')
                    )
                    st.markdown(
                        f'**[{number}] {label}**  \n'
                        f'{format_location(source)} · 相似度 {source["score"]:.3f}'
                    )
                    quoted = '\n'.join(
                        f'> {line}' if line.strip() else '>' for line in source['text'].splitlines()
                    )
                    st.markdown(quoted)
                    if number < len(message['sources']):
                        st.divider()

question = st.chat_input('基于文档提问…', disabled=not documents)
if question:
    # 本轮问答直接渲染在当前页面，写入历史后不再 rerun，避免生成结束立即拆除流式节点
    with st.chat_message('user'):
        st.markdown(question)

    # state 由检索工具回填：sources 顺序即 [1]、[2] 的编号顺序
    state = {'sources': [], 'tool_called': False, 'query': ''}
    with st.chat_message('assistant'):
        placeholder = st.empty()
        try:
            with placeholder.container():
                answer = st.write_stream(
                    answer_stream(question, history, chat_model, top_k, state)
                )
        except Exception as exc:
            # 生成中断时用错误提示覆盖半截内容，且不写历史
            placeholder.error(f'回答失败：{exc}')
            st.stop()

        answer = (answer or '').strip()
        if not state['tool_called']:
            # 模型没有检索就作答：按“没检索到”处理，不保存未基于材料的回答
            answer = '本次没有调用知识库检索，无法基于文档回答。请换一种问法再试。'
            placeholder.warning(answer)
        elif not answer:
            placeholder.error('模型没有返回内容，请重试。')
            st.stop()

    if history:
        touch_session(session_id)
    else:
        touch_session(session_id, question.strip()[:30])
    add_message(session_id, 'user', question)
    add_message(session_id, 'assistant', answer, state['sources'])

