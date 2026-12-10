"""Ask an independent question and inspect the evidence used to answer it."""
from pathlib import Path

import streamlit as st

from src.dashboard.services.data_service import DataService
from src.dashboard.services.qa_service import QuestionAnswerError, answer_question


def render() -> None:
    st.header('💬 网页问答')
    st.caption('选择知识库，输入问题。回答会附上引用，你可以展开原文核对。每次提问独立处理。')
    collections = DataService().list_collections()
    if not collections:
        st.info('还没有知识库，请先到「文档导入」上传一份 PDF。')
        return
    default = collections.index('cmrc_practice') if 'cmrc_practice' in collections else 0
    collection = st.selectbox('知识库', collections, index=default, key='qa_collection')
    top_k = st.number_input('最多参考几个片段', min_value=1, max_value=10, value=3, key='qa_top_k')
    with st.form('qa_question_form'):
        query = st.text_area('你的问题', placeholder='例如：锣鼓经常用的节奏型称为什么？', key='qa_question')
        submitted = st.form_submit_button('提问', type='primary')
    st.caption('点击提问会调用当前配置的向量和回答模型，产生相应 API 用量。')

    if submitted:
        st.session_state.pop('qa_result', None)
        if not query.strip():
            st.warning('请输入问题后再提问。')
        else:
            try:
                with st.spinner('正在检索资料并生成回答…'):
                    st.session_state['qa_result'] = answer_question(query.strip(), collection, int(top_k))
            except QuestionAnswerError as exc:
                st.error(str(exc))

    result = st.session_state.get('qa_result')
    if result is None or result.collection != collection:
        return
    st.divider()
    st.subheader('回答')
    st.caption(f'本次问题：{result.query} · 知识库：{result.collection}')
    for warning in result.warnings:
        st.warning(warning)
    if result.abstained:
        st.info('现有资料不足以回答这个问题。')
    st.markdown(result.answer)
    st.caption(f'耗时 {result.elapsed_ms / 1000:.2f} 秒 · 向量召回 {result.dense_count} 个片段 · '
               f'关键词召回 {result.sparse_count} 个片段 · 回答参考 {len(result.contexts)} 个片段')
    if result.contexts:
        st.subheader('参考资料')
        for context in result.contexts:
            source = context.get('source') or '来源未记录'
            with st.expander(f"[{context['citation']}] {Path(source).name}", expanded=True):
                st.caption(f"来源：{source} · 片段编号：{context.get('chunk_index', '—')} · ID：{context['id']}")
                st.text(context['text'])
