"""Overview page – system configuration and data statistics.

Displays:
- Component configuration cards (LLM, Embedding, VectorStore …)
- Collection statistics (document count, chunk count, image count)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import streamlit as st
from src.dashboard.labels import zh_label

from src.dashboard.services.config_service import ConfigService


def _safe_collection_stats() -> Dict[str, Any]:
    """Attempt to load collection statistics from ChromaDB.

    Returns empty dict on failure so the page still renders.
    """
    try:
        from src.settings import load_settings, resolve_path
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        settings = load_settings()
        persist_dir = str(
            resolve_path(settings.vector_store.persist_directory)
        )
        client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        stats: Dict[str, Any] = {}
        for col in client.list_collections():
            name = col.name if hasattr(col, "name") else str(col)
            collection = client.get_collection(name)
            stats[name] = {"chunk_count": collection.count()}
        return stats
    except Exception:
        return {}


def render() -> None:
    """Render the Overview page."""
    st.header("📊 系统总览")

    # ── Component configuration cards ──────────────────────────────
    st.subheader("🔧 组件配置")

    try:
        config_service = ConfigService()
        cards = config_service.get_component_cards()
    except Exception as exc:
        st.error(f"配置加载失败： {exc}")
        return

    cols = st.columns(min(len(cards), 3))
    for idx, card in enumerate(cards):
        with cols[idx % len(cols)]:
            st.markdown(f"**{zh_label(card.name)}**")
            st.caption(f"服务提供方: `{zh_label(card.provider)}`  \n模型: `{zh_label(card.model)}`")
            with st.expander("详情"):
                for k, v in card.extra.items():
                    st.text(f"{zh_label(k)}：{zh_label(v)}")

    # ── Collection statistics ──────────────────────────────────────
    st.subheader("📁 知识库统计")

    stats = _safe_collection_stats()
    if stats:
        stat_cols = st.columns(min(len(stats), 4))
        for idx, (name, info) in enumerate(sorted(stats.items())):
            with stat_cols[idx % len(stat_cols)]:
                count = info.get("chunk_count", "?")
                st.metric(label=name, value=count)
                if count == 0 or count == "?":
                    st.caption("⚠️ 空")
    else:
        st.warning(
            "**尚无知识库，或数据库暂不可用。**"
            "请前往“文档导入”页面上传文档。"
        )

    # ── Trace file statistics ──────────────────────────────────────
    st.subheader("📈 运行记录统计")

    from src.settings import resolve_path
    traces_path = resolve_path("logs/traces.jsonl")
    if traces_path.exists():
        line_count = sum(1 for _ in traces_path.open(encoding="utf-8"))
        if line_count > 0:
            st.metric("记录总数", line_count)
        else:
            st.info("暂无运行记录，请先导入文档或执行检索。")
    else:
        st.info("暂无运行记录，请先导入文档或执行检索。")
