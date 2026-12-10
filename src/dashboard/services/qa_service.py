"""网页单次问答的总流程：检索证据，再调用回答模型，最后保存追踪。"""
from dataclasses import dataclass, field
import time

from src.bootstrap import build_retrieval
from src.dashboard.services.data_service import DataService
from src.generation.answer_generator import GroundedAnswerGenerator
from src.observability.trace import TraceCollector, TraceContext
from src.settings import load_settings


class QuestionAnswerError(RuntimeError):
    """可安全展示给用户的问答错误，仅保留阶段和说明，不暴露服务商返回的原始错误正文。"""

    def __init__(self, stage: str, message: str):
        """输入错误阶段和用户可读消息，初始化异常对象；关键调用是 RuntimeError 的构造方法，无返回值。"""
        super().__init__(message)
        self.stage = stage


@dataclass
class QuestionAnswer:
    query: str
    collection: str
    answer: str = ''
    abstained: bool = False
    contexts: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    elapsed_ms: float = 0
    dense_count: int = 0
    sparse_count: int = 0


def answer_question(query: str, collection: str, top_k: int = 3) -> QuestionAnswer:
    """在指定知识库回答一个独立问题。

    输入：query 为问题，collection 为已存在的知识库名，top_k 为最多交给模型的片段数（1 到 10）。
    输出：QuestionAnswer，包含答案、实际参考片段、是否拒答、耗时和降级提示。
    关键调用：build_retrieval 组装检索，hybrid_search.search 双路召回，可选 reranker.rerank 重排，GroundedAnswerGenerator 生成一次回答。
    没有证据时不调用回答模型。检索和生成错误转换成安全的 QuestionAnswerError；TraceCollector 保存过程，日志写入失败不丢弃已有答案。"""
    query = query.strip()
    if not query:
        raise QuestionAnswerError('validation', '请输入问题。')
    if not 1 <= top_k <= 10:
        raise QuestionAnswerError('validation', '检索片段数应在 1 到 10 之间。')
    if collection not in DataService().list_collections():
        raise QuestionAnswerError('validation', '知识库不存在，请刷新页面后重新选择。')

    result = QuestionAnswer(query=query, collection=collection)
    trace = TraceContext(trace_type='query')
    trace.metadata.update(query=query, collection=collection, top_k=top_k, source='web_qa')
    started = time.perf_counter()
    stage = 'configuration'
    try:
        settings = load_settings()
        components = build_retrieval(settings, collection)
        stage = 'retrieval'
        rerank = components.reranker.is_enabled
        details = components.hybrid_search.search(
            query=query, top_k=top_k * 2 if rerank else top_k,
            return_details=True, trace=trace,
        )
        result.dense_count = len(details.dense_results or [])
        result.sparse_count = len(details.sparse_results or [])
        if details.used_fallback:
            result.warnings.append('部分检索失败，已降级使用可用的检索结果。')
        chunks = details.results
        if not chunks:
            if details.used_fallback:
                raise QuestionAnswerError('retrieval', '检索发生异常且未取得资料，请检查模型连接和检索记录后重试。')
            result.answer = '没有检索到可用资料，请确认该知识库已导入文档，或换一种问法。'
            result.abstained = True
            trace.metadata['status'] = 'empty'
            return result

        if rerank:
            try:
                ranked = components.reranker.rerank(query=query, results=chunks, top_k=top_k, trace=trace)
                if ranked.used_fallback:
                    result.warnings.append('重排未成功，使用原检索顺序。')
                chunks = ranked.results
            except Exception:
                result.warnings.append('重排未成功，使用原检索顺序。')
        chunks = chunks[:top_k]
        stage = 'generation'
        tick = time.perf_counter()
        generated = GroundedAnswerGenerator(settings)(query, chunks)
        result.answer = generated['answer']
        result.abstained = generated['abstained']
        result.contexts = generated['contexts']
        if not result.abstained and generated.get('citation_id_validity', 0) < 1:
            result.warnings.append('回答中的引用缺失或编号无效，请对照下方原文核实。')
        trace.record_stage('generation', {
            'answer': result.answer, 'abstained': result.abstained,
            'contexts': result.contexts, 'usage': generated.get('usage', {}),
        }, elapsed_ms=(time.perf_counter() - tick) * 1000)
        trace.metadata['status'] = 'ok'
        return result
    except QuestionAnswerError:
        trace.metadata.update(status='error', error_stage=stage)
        raise
    except Exception as exc:
        trace.metadata.update(status='error', error_stage=stage, error_type=type(exc).__name__)
        messages = {
            'configuration': '问答组件初始化失败，请检查模型配置与知识库状态。',
            'retrieval': '检索失败，请检查向量服务连接及知识库状态后重试。',
            'generation': '回答生成失败，请检查回答模型连接或稍后重试。',
        }
        raise QuestionAnswerError(stage, messages[stage]) from None
    finally:
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        trace.finish()
        try:
            TraceCollector().collect(trace)
        except Exception:
            result.warnings.append('本次检索记录未保存，但不影响已获得的回答。')
