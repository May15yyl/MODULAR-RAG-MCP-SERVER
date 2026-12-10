"""Modular RAG Dashboard – multi-page Streamlit application.

Entry-point: ``streamlit run src/dashboard/app.py``

Pages are registered via ``st.navigation()`` and rendered by their
respective modules under ``pages/``.  Pages not yet implemented show
a placeholder message.
"""

from __future__ import annotations

import streamlit as st


# ── Page definitions ─────────────────────────────────────────────────

def _page_overview() -> None:
    from src.dashboard.pages.overview import render
    render()


def _page_data_browser() -> None:
    from src.dashboard.pages.data_browser import render
    render()


def _page_ingestion_manager() -> None:
    from src.dashboard.pages.ingestion_manager import render
    render()


def _page_ingestion_traces() -> None:
    from src.dashboard.pages.ingestion_traces import render
    render()


def _page_query_traces() -> None:
    from src.dashboard.pages.query_traces import render
    render()


def _page_evaluation_panel() -> None:
    from src.dashboard.pages.evaluation_panel import render
    render()


def _page_question_answer() -> None:
    from src.dashboard.pages.question_answer import render
    render()


# ── Navigation ───────────────────────────────────────────────────────

pages = [
    st.Page(_page_overview, title="系统总览", icon="📊", default=True),
    st.Page(_page_question_answer, title="网页问答", icon="💬", url_path="ask"),
    st.Page(_page_data_browser, title="文档浏览", icon="🔍"),
    st.Page(_page_ingestion_manager, title="文档导入", icon="📥"),
    st.Page(_page_ingestion_traces, title="导入记录", icon="🔬"),
    st.Page(_page_query_traces, title="检索记录", icon="🔎"),
    st.Page(_page_evaluation_panel, title="效果评估", icon="📏"),
]


def main() -> None:
    st.set_page_config(
        page_title="模块化 RAG 管理台",
        page_icon="📊",
        layout="wide",
    )

    st.markdown("""<style>
    [data-testid="stFileUploaderDropzoneInstructions"] {font-size:0;}
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {display:none;}
    [data-testid="stFileUploaderDropzoneInstructions"]::after {
      content:"将文件拖到这里，或点击右侧选择文件"; font-size:14px;}
    [data-testid="stFileUploaderDropzone"] button {font-size:0;}
    [data-testid="stFileUploaderDropzone"] button::after {content:"选择文件";font-size:14px;}
    </style>""", unsafe_allow_html=True)

    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
else:
    # When run directly via `streamlit run app.py`
    main()
