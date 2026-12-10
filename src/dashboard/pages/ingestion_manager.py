"""Ingestion Manager page – upload files, trigger ingestion, delete documents.

Layout:
1. File uploader + collection selector
2. Ingest button → progress bar (using on_progress callback)
3. Document list with delete buttons
"""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from src.dashboard.labels import zh_label

from src.dashboard.services.data_service import DataService


def _run_ingestion(
    uploaded_file: "st.runtime.uploaded_file_manager.UploadedFile",
    collection: str,
    progress_bar: "st.delta_generator.DeltaGenerator",
    status_text: "st.delta_generator.DeltaGenerator",
) -> None:
    """Save the uploaded file to a temp location and run the pipeline."""
    from src.settings import load_settings
    from src.observability.trace import TraceContext, TraceCollector
    from src.ingestion.pipeline import IngestionPipeline

    settings = load_settings()

    # Write uploaded file to a temp location
    suffix = Path(uploaded_file.name).suffix
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    _STAGE_LABELS = {
        "integrity": "🔍 正在检查文件完整性…",
        "load": "📄 正在读取文档…",
        "split": "✂️ 正在切分文本…",
        "transform": "🔄 正在优化文本并补充信息…",
        "embed": "🔢 正在生成向量…",
        "upsert": "💾 正在存入数据库…",
    }

    def on_progress(stage: str, current: int, total: int) -> None:
        frac = (current - 1) / total  # stage just started, show partial progress
        label = _STAGE_LABELS.get(stage, stage)
        progress_bar.progress(frac, text=f"[{current}/{total}] {label}")
        status_text.caption(label)

    trace = TraceContext(trace_type="ingestion")
    trace.metadata["source_path"] = uploaded_file.name
    trace.metadata["collection"] = collection
    trace.metadata["source"] = "dashboard"

    try:
        pipeline = IngestionPipeline(settings, collection=collection)
        pipeline.run(
            file_path=tmp_path,
            trace=trace,
            on_progress=on_progress,
        )
        progress_bar.progress(1.0, text="✅ 完成")
        status_text.success(f"已成功导入 **{uploaded_file.name}**，目标知识库为 **{collection}**.")
    except Exception as exc:
        status_text.error(f"导入失败： {exc}")
    finally:
        TraceCollector().collect(trace)
        # Clean up temp file
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def render() -> None:
    """Render the Ingestion Manager page."""
    st.header("📥 文档导入")

    # ── Upload section ─────────────────────────────────────────────
    st.subheader("📤 上传并导入")

    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded = st.file_uploader(
            "选择要导入的文件",
            type=["pdf", "txt", "md", "docx"],
            key="ingest_uploader",
        )
    with col2:
        collection = st.text_input("知识库", value="default", key="ingest_collection")

    if uploaded is not None:
        if st.button("🚀 开始导入", key="btn_ingest"):
            progress_bar = st.progress(0, text="正在准备…")
            status_text = st.empty()
            _run_ingestion(uploaded, collection.strip() or "default", progress_bar, status_text)

    st.divider()

    # ── Document management section ────────────────────────────────
    st.subheader("🗑️ 文档管理")

    try:
        svc = DataService()
        docs = svc.list_documents()
    except Exception as exc:
        st.error(f"文档加载失败： {exc}")
        return

    if not docs:
        st.info(
            "**尚未导入文档。**"
            "请在上方上传文件，然后点击\"开始导入\开始。"
        )
        return

    for idx, doc in enumerate(docs):
        col_info, col_btn = st.columns([4, 1])
        with col_info:
            st.markdown(
                f"**{doc['source_path']}** — "
                f"知识库：`{doc.get('collection', '—')}` | "
                f"片段数：{doc['chunk_count']} | "
                f"图片数：{doc['image_count']}"
            )
        with col_btn:
            if st.button("🗑️ 删除", key=f"del_{idx}"):
                try:
                    result = svc.delete_document(
                        source_path=doc["source_path"],
                        collection=doc.get("collection", "default"),
                        source_hash=doc.get("source_hash"),
                    )
                    if result.success:
                        st.success(
                            f"已删除：{result.chunks_deleted} 个文本片段、"
                            f"{result.images_deleted} 张图片。"
                        )
                        st.rerun()
                    else:
                        st.warning(f"部分数据删除失败，错误： {result.errors}")
                except Exception as exc:
                    st.error(f"删除失败： {exc}")
