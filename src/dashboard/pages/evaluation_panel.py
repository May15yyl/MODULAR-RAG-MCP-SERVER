"""Evaluation Panel page – run evaluations and view metrics.

Layout:
1. Configuration section: select evaluator backend, golden test set, top_k
2. Run button with progress indicator
3. Results section: aggregate metrics, per-query detail table
4. Optional: historical evaluation results comparison
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st
from src.dashboard.labels import zh_label

logger = logging.getLogger(__name__)

# Default golden test set location
DEFAULT_GOLDEN_SET = Path("config/evaluation/baseline_a_dev.json")
# Evaluation results history file
EVAL_HISTORY_PATH = Path("logs/eval_history.jsonl")


def render() -> None:
    """Render the Evaluation Panel page."""
    st.header("📏 效果评估")
    st.markdown(
        "使用**标准测试集**衡量检索"
        "与回答生成质量。结果包含逐条问题详情和"
        "总体指标。"
    )

    # ── Configuration Section ──────────────────────────────────────
    st.subheader("⚙️ 配置")

    col1, col2, col3 = st.columns(3)

    with col1:
        backend = st.selectbox(
            "评估方式",
            options=["custom", "ragas", "composite"],
            format_func=zh_label,
            index=0,
            key="eval_backend",
            help="选择评估所使用的方法。",
        )

    if backend in ("custom", "composite"):
        st.info("检索评测需要真实的 expected_chunk_ids 标注。可使用 config/evaluation/baseline_a_dev.json，并指定 demo_zh 知识库。无答案题请标记 answerable=false。")

    with col2:
        top_k = st.number_input(
            "Top-K",
            min_value=1,
            max_value=50,
            value=3,
            key="eval_top_k",
            help="每个问题最多检索的文本片段数。",
        )

    with col3:
        collection = st.text_input(
            "知识库（选填）",
            value="demo_zh",
            key="eval_collection",
            help="仅检索指定知识库。",
        )

    # Golden test set file selection
    golden_path_str = st.text_input(
        "标准测试集路径",
        value=str(DEFAULT_GOLDEN_SET),
        key="eval_golden_path",
        help="填写标准测试集 JSON 文件的路径。",
    )
    golden_path = Path(golden_path_str)

    # Validate golden set exists
    if not golden_path.exists():
        st.warning(
            f"⚠️ **未找到标准测试集：** `{golden_path}`. "
            "请创建包含测试问题与预期结果的 JSON 文件。"
            "格式可参考 `tests/fixtures/golden_test_set.json`。"
        )

    # ── Answer Input Section (for Ragas) ───────────────────────────
    user_answers: Dict[int, str] = {}
    if backend == "ragas" and golden_path.exists():
        st.divider()
        st.subheader("✏️ 填写回答")
        st.caption(
            "**RAGAS 需要 Query + Context + Answer 三要素来评估。**"
            "日志中仅包含 Query 和检索到的上下文（Context），"
            "请为每个测试用例填写实际的系统回答（Answer），"
            "以便获得有意义的 faithfulness 和 answer_relevancy 评分。"
        )
        try:
            _test_cases = _load_golden_queries(golden_path)
            for tc_idx, tc in enumerate(_test_cases):
                ans_key = f"eval_answer_tc_{tc_idx}"
                default_val = ""
                q_preview = tc["query"][:60] + ("…" if len(tc["query"]) > 60 else "")
                user_ans = st.text_area(
                    f"Q{tc_idx + 1}: {q_preview}",
                    value=st.session_state.get(ans_key, default_val),
                    height=80,
                    key=ans_key,
                    placeholder="请输入该问题对应的系统回答…",
                    help=(
                        f"问题： {tc['query']}\n\n"
                        "填写 LLM 生成的回答或期望的回答文本。"
                        "Ragas 会基于此评估 faithfulness（忠实度）和 answer_relevancy（相关性）。"
                    ),
                )
                if user_ans.strip():
                    user_answers[tc_idx] = user_ans.strip()

            # Show fill status
            filled = len(user_answers)
            total = len(_test_cases)
            if filled < total:
                st.warning(f"⚠️ 已填写 {filled}/{total} 个回答。未填写的用例将调用模型生成真实回答（产生 API 用量）。")
            else:
                st.success(f"✅ 所有 {total} 个回答已填写。")
        except Exception as exc:
            st.warning(f"无法加载测试用例预览: {exc}")

    # ── Run Evaluation ─────────────────────────────────────────────
    st.divider()

    st.caption("运行会产生模型 API 用量。当前默认是 12 题开发集；正式 A 基线请使用命令行，以保存版本指纹与完整报告。")
    run_clicked = st.button(
        "▶️  开始评估",
        type="primary",
        key="eval_run_btn",
        disabled=not golden_path.exists(),
    )

    if run_clicked:
        _run_evaluation(
            backend=backend,
            golden_path=golden_path,
            top_k=int(top_k),
            collection=collection.strip() or None,
            user_answers=user_answers if user_answers else None,
        )

    # ── Historical Results ─────────────────────────────────────────
    st.divider()
    _render_history()


def _run_evaluation(
    backend: str,
    golden_path: Path,
    top_k: int,
    collection: Optional[str],
    user_answers: Optional[Dict[int, str]] = None,
) -> None:
    """Execute an evaluation run and display results.

    Attempts to load the evaluator, run the golden test set, and
    display aggregate + per-query metrics.  Falls back to a graceful
    error message on failure.
    """
    with st.spinner("正在加载评估器并执行评估…"):
        try:
            report_dict = _execute_evaluation(
                backend=backend,
                golden_path=golden_path,
                top_k=top_k,
                collection=collection,
                user_answers=user_answers,
            )
        except Exception as exc:
            st.error(f"❌ 评估失败： {exc}")
            logger.exception("Evaluation failed")
            return

    # ── Display results ────────────────────────────────────────────
    if report_dict.get("failed_queries", 0):
        st.error(f"评测有 {report_dict['failed_queries']} 道题失败，请查看失败详情；不能把缺失分数当作成功。")
    else:
        st.success("✅ 评估完成！")
    st.caption("均分仅统计有分数的题目；下表列出每项指标的适用题数、成功评分数和缺失数。")
    st.json(report_dict.get("metric_statistics", {}))
    with st.expander("失败详情"):
        st.json([{k:r.get(k) for k in ("case_id", "query", "error_stage", "error_type")}
                 for r in report_dict.get("query_results", []) if r.get("status") == "error"])

    _render_aggregate_metrics(report_dict)
    _render_query_details(report_dict)

    # Save to history
    _save_to_history(report_dict)


def _execute_evaluation(
    backend: str,
    golden_path: Path,
    top_k: int,
    collection: Optional[str],
    user_answers: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Run the evaluation pipeline and return the report dict.

    This function imports heavy dependencies lazily to keep the
    dashboard responsive when the page is not used.
    """
    from dataclasses import replace as dc_replace

    from src.settings import load_settings
    from src.evaluation.evaluators.evaluator_factory import EvaluatorFactory
    from src.evaluation.runner import EvalRunner, load_test_set

    settings = load_settings()

    # Override evaluator provider from UI selection — build a new full
    # Settings object so that RagasEvaluator can still access .llm / .embedding.
    eval_settings = settings.evaluation
    overridden_eval = type(eval_settings)(
        enabled=True,
        provider=backend,
        metrics=eval_settings.metrics if hasattr(eval_settings, "metrics") else [],
    )
    # Replace only the evaluation sub-config in the full settings
    settings_with_override = dc_replace(settings, evaluation=overridden_eval)

    evaluator = EvaluatorFactory.create(settings_with_override)

    target_collection = collection or "default"
    components = _try_create_retrieval(settings, target_collection)
    hybrid_search = components.hybrid_search if components is not None else None
    reranker = components.reranker if components is not None else None
    if reranker is not None and not reranker.is_enabled:
        reranker = None

    from src.generation.answer_generator import GroundedAnswerGenerator

    # Build answer_override map: index → user-provided answer text
    # EvalRunner will use these instead of auto-generating from chunks.
    runner = EvalRunner(
        settings=settings,
        hybrid_search=hybrid_search,
        evaluator=evaluator,
        answer_overrides=user_answers,
        answer_generator=GroundedAnswerGenerator(settings),
        reranker=reranker,
    )

    report = runner.run(
        test_set_path=golden_path,
        top_k=top_k,
        collection=collection,
    )

    return report.to_dict()


def _try_create_retrieval(settings: Any, collection: str = "default") -> Any:
    """Attempt to construct collection-bound retrieval and its optional reranker.

    Returns None if required dependencies are not available
    (e.g., no indexed data).
    """
    try:
        from src.bootstrap import build_retrieval
        return build_retrieval(settings, collection)
    except Exception as exc:
        logger.warning("Could not create HybridSearch: %s", exc)
        return None


def _render_aggregate_metrics(report: Dict[str, Any]) -> None:
    """Display aggregate metrics as metric cards."""
    st.subheader("📊 总体指标")

    agg = report.get("aggregate_metrics", {})

    if not agg:
        st.info("暂无总体指标。")
        return

    cols = st.columns(min(len(agg), 4))
    for idx, (name, value) in enumerate(sorted(agg.items())):
        with cols[idx % len(cols)]:
            st.metric(
                label=zh_label(name),
                value=f"{value:.4f}",
            )

    st.caption(
        f"评估方式： **{report.get('evaluator_name', '—')}** · "
        f"问题数： **{report.get('query_count', 0)}** · "
        f"总耗时： **{report.get('total_elapsed_ms', 0):.0f} ms**"
    )


def _render_query_details(report: Dict[str, Any]) -> None:
    """Display per-query evaluation results in an expandable table."""
    st.subheader("🔍 逐条问题详情")

    query_results = report.get("query_results", [])
    if not query_results:
        st.info("暂无逐条问题结果。")
        return

    for idx, qr in enumerate(query_results):
        query = qr.get("query", "—")
        elapsed = qr.get("elapsed_ms", 0)
        metrics = qr.get("metrics", {})

        # Build metric summary for the expander label
        metric_summary = " · ".join(
            f"{zh_label(k)}: {v:.3f}" for k, v in sorted(metrics.items())
        )
        if not metric_summary:
            metric_summary = "无指标"

        with st.expander(
            f"**Q{idx + 1}**: {query[:80]} — {elapsed:.0f} ms — {metric_summary}",
            expanded=False,
        ):
            # Metrics
            if metrics:
                mcols = st.columns(min(len(metrics), 4))
                for midx, (mname, mval) in enumerate(sorted(metrics.items())):
                    with mcols[midx % len(mcols)]:
                        st.metric(zh_label(mname), f"{mval:.4f}")

            # Retrieved chunks
            chunks = qr.get("retrieved_chunk_ids", [])
            if chunks:
                st.markdown(f"**检索到的文本片段** ({len(chunks)}):")
                st.code(", ".join(chunks[:20]), language=None)

            # Generated answer
            answer = qr.get("generated_answer")
            if answer:
                st.markdown("**生成的回答：**")
                st.text(answer[:500])


def _render_history() -> None:
    """Display historical evaluation results for comparison."""
    st.subheader("📈 评估历史")

    history = _load_history()
    if not history:
        st.info(
            "**暂无评估历史。**"
            "请在上方配置评估方式，并点击“开始评估”。"
            "结果将保存在这里，方便对比多次评估。"
        )
        return

    # Show recent runs as a table
    rows = []
    for entry in history[-10:]:  # last 10 runs
        rows.append(
            {
                "时间": entry.get("timestamp", "—"),
                "评估方式": entry.get("evaluator_name", "—"),
                "问题数": entry.get("query_count", 0),
                "耗时（毫秒）": round(entry.get("total_elapsed_ms", 0)),
                **{
                    zh_label(k): round(v, 4)
                    for k, v in entry.get("aggregate_metrics", {}).items()
                },
            }
        )

    st.dataframe(rows, use_container_width=True)


def _save_to_history(report: Dict[str, Any]) -> None:
    """Append an evaluation report to the history file."""
    try:
        EVAL_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **report,
        }
        with EVAL_HISTORY_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("Failed to save evaluation history: %s", exc)


def _load_history() -> List[Dict[str, Any]]:
    """Load evaluation history from JSONL file."""
    if not EVAL_HISTORY_PATH.exists():
        return []

    entries: List[Dict[str, Any]] = []
    try:
        with EVAL_HISTORY_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception as exc:
        logger.warning("Failed to load evaluation history: %s", exc)

    return entries


def _load_golden_queries(golden_path: Path) -> List[Dict[str, Any]]:
    """Load test cases from golden test set for display in the UI.

    Returns list of dicts with at least 'query' and optionally
    'reference_answer' keys.
    """
    with golden_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("test_cases", [])
