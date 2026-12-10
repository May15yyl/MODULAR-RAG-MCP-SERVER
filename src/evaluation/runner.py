"""逐题执行评估并保留失败结果；用户等待的检索与生成耗时和额外评审耗时分开统计。"""
from __future__ import annotations
import json, math, time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional, Dict, List, Sequence

@dataclass
class GoldenTestCase:
    query: str
    expected_chunk_ids: List[str] = field(default_factory=list)
    expected_sources: List[str] = field(default_factory=list)
    reference_answer: Optional[str] = None
    case_id: str = ''
    category: str = 'unspecified'
    answerable: Optional[bool] = None
    evidence_groups: List[List[str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        """输入题目字典，只保留 GoldenTestCase 定义过的字段，返回题目对象，忽略额外说明字段。"""
        return cls(**{k:v for k,v in data.items() if k in cls.__dataclass_fields__})

@dataclass
class QueryResult:
    query: str
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    generated_answer: Optional[str] = None
    metrics: Dict[str,float] = field(default_factory=dict)
    elapsed_ms: float = 0.0  # 只统计检索和生成耗时，不包含评审模型打分。
    status: str = 'ok'
    error_stage: Optional[str] = None
    error_type: Optional[str] = None
    case_id: str = ''
    category: str = 'unspecified'
    reference_answer: Optional[str] = None
    answerable: Optional[bool] = None
    eligible_metrics: List[str] = field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    evaluation_ms: float = 0.0
    contexts: List[dict] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    abstained: Optional[bool] = None

@dataclass
class EvalReport:
    query_results: List[QueryResult] = field(default_factory=list)
    aggregate_metrics: Dict[str,float] = field(default_factory=dict)
    total_elapsed_ms: float = 0.0
    evaluator_name: str = ''
    test_set_path: str = ''
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        """把本次报告转成字典，计算成功数、失败数、每个指标覆盖题数与缺失按零计算的下界；输出可保存为 JSON 的结果。"""
        rows=self.query_results
        keys=set(k for r in rows for k in r.eligible_metrics) | set(self.aggregate_metrics)
        statistics={}
        for key in sorted(keys):
            eligible=[r for r in rows if key in r.eligible_metrics or key in r.metrics]
            scored=[r.metrics[key] for r in eligible if key in r.metrics]
            statistics[key]={'eligible_count':len(eligible),'scored_count':len(scored),
                'missing_count':len(eligible)-len(scored),
                'mean_on_scored':sum(scored)/len(scored) if scored else None,
                'lower_bound_missing_as_zero':sum(scored)/len(eligible) if eligible else None}
        return {**asdict(self), 'query_count':len(rows),
                'successful_queries':sum(r.status=='ok' for r in rows),
                'failed_queries':sum(r.status!='ok' for r in rows),
                'aggregate_metrics_scope':'scored cases only; always inspect metric_statistics',
                'metric_statistics':statistics,
                'latency_scope':'elapsed_ms excludes evaluation_ms; total_elapsed_ms includes judging'}

def load_test_set(path):
    """读取指定 JSON 题集，调用 GoldenTestCase.from_dict 逐题转换并返回列表；缺少 test_cases 字段时报错。"""
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if 'test_cases' not in data:
        raise ValueError("Invalid golden test set format: missing 'test_cases' key")
    return [GoldenTestCase.from_dict(row) for row in data['test_cases']]

class EvalRunner:
    def __init__(self, settings=None, hybrid_search=None, evaluator=None,
                 answer_generator=None, answer_overrides=None, reranker=None):
        """接收配置、检索器、评估器及可选生成器、人工答案和重排器，保存依赖；构造时不查询、不调用模型，无返回值。"""
        self.settings=settings; self.hybrid_search=hybrid_search; self.evaluator=evaluator
        self.answer_generator=answer_generator; self.answer_overrides=answer_overrides or {}
        self.reranker=reranker

    def run(self, test_set_path, top_k=10, collection=None):
        """输入题集路径、返回数量及知识库，先 load_test_set，再调用 run_cases；返回 EvalReport，题集或配置无效时报错。"""
        if self.evaluator is None:
            raise ValueError('EvalRunner requires an evaluator.')
        if top_k < 1: raise ValueError('top_k must be positive')
        cases=load_test_set(test_set_path)
        return self.run_cases(cases, top_k, collection, test_set_path=str(test_set_path))

    def run_cases(
        self,
        cases: Sequence[GoldenTestCase],
        top_k: int = 10,
        collection: Optional[str] = None,
        *,
        test_set_path: str | Path = '',
        on_progress: Optional[Callable[[int, int, QueryResult], None]] = None,
    ) -> EvalReport:
        """按顺序运行一组题目并生成完整报告。

        输入：cases 为已解析题目列表，top_k 为召回数量，collection 为知识库；可选 on_progress 接收已完成数量、总数和当前结果。
        输出：EvalReport，包含所有题目结果、汇总指标和耗时，失败题也保留。
        关键调用：_evaluate_single 逐题处理，_aggregate_metrics 合并已取得的分数。
        进度回调的异常会直接向上传递；参考答案只交给评估器，不用于检索或生成。"""
        if self.evaluator is None:
            raise ValueError('EvalRunner requires an evaluator.')
        if top_k < 1: raise ValueError('top_k must be positive')
        if not cases: raise ValueError('Golden test set is empty.')
        report=EvalReport(evaluator_name=type(self.evaluator).__name__, test_set_path=str(test_set_path))
        start=time.perf_counter()
        for i,case in enumerate(cases):
            result = self._evaluate_single(case,top_k,collection,self.answer_overrides.get(i))
            report.query_results.append(result)
            if on_progress is not None:
                on_progress(i + 1, len(cases), result)
        report.total_elapsed_ms=(time.perf_counter()-start)*1000
        report.aggregate_metrics=self._aggregate_metrics(report.query_results)
        return report

    def _evaluate_single(self, test_case, top_k=10, collection=None, answer_override=None):
        """执行一道题，输入题目、返回数量、知识库及可选人工答案；依次校验标注、_retrieve、_generate_answer 和 evaluator.evaluate；返回 QueryResult，失败阶段和类型会保留在结果中。"""
        tc=test_case
        qr=QueryResult(query=tc.query,case_id=tc.case_id,category=tc.category,
                       reference_answer=tc.reference_answer,answerable=tc.answerable)
        label_based=getattr(self.evaluator,'requires_relevance_labels',False) is True
        metric_names=getattr(self.evaluator,'metrics',getattr(self.evaluator,'_metric_names',[]))
        qr.eligible_metrics=list(metric_names) if isinstance(metric_names,(list,tuple)) else []
        if label_based and tc.answerable is False:
            qr.eligible_metrics=[]
        if tc.evidence_groups: qr.eligible_metrics.extend(['evidence_coverage','all_evidence_found'])
        if self.answer_generator is not None and tc.answerable is not None:
            qr.eligible_metrics.append('abstention_correct')
        start=time.perf_counter(); stage='validation'
        try:
            if label_based and tc.answerable is not False and not tc.expected_chunk_ids:
                raise ValueError('Missing relevance annotations')
            if tc.answerable is False and (tc.expected_chunk_ids or tc.evidence_groups):
                raise ValueError('Unanswerable case must not have required evidence')
            stage='retrieval'; tick=time.perf_counter()
            try: chunks=self._retrieve(tc.query,top_k,collection)
            finally: qr.retrieval_ms=(time.perf_counter()-tick)*1000
            qr.retrieved_chunk_ids=[self._get_chunk_id(c) for c in chunks]
            qr.contexts=[{'id':self._get_chunk_id(c),'text':self._text(c)} for c in chunks]
            if tc.evidence_groups:
                qr.eligible_metrics.extend(['evidence_coverage','all_evidence_found'])
                hits=[bool(set(g)&set(qr.retrieved_chunk_ids)) for g in tc.evidence_groups]
                qr.metrics.update(evidence_coverage=sum(hits)/len(hits),all_evidence_found=float(all(hits)))
            stage='generation'; tick=time.perf_counter()
            try:
                if answer_override is not None:
                    answer=answer_override
                elif self.answer_generator is not None:
                    answer=self.answer_generator(tc.query,chunks)
                else:
                    answer=None  # 只评估检索时不生成答案，不能把拼接原文当成模型回答。
                if isinstance(answer,dict):
                    qr.generated_answer=answer['answer']; qr.abstained=answer['abstained']
                    qr.usage=answer.get('usage',{})
                    qr.contexts=answer.get('contexts',qr.contexts)
                    if not qr.abstained:
                        qr.eligible_metrics.append('citation_id_validity')
                        qr.metrics['citation_id_validity']=answer['citation_id_validity']
                    if tc.answerable is not None:
                        qr.eligible_metrics.append('abstention_correct')
                        qr.metrics['abstention_correct']=float(qr.abstained == (not tc.answerable))
                else: qr.generated_answer=answer
            finally: qr.generation_ms=(time.perf_counter()-tick)*1000
            qr.elapsed_ms=(time.perf_counter()-start)*1000
            stage='evaluation'; tick=time.perf_counter()
            try:
                if not (label_based and tc.answerable is False):
                    metrics=self.evaluator.evaluate(query=tc.query,retrieved_chunks=chunks,
                        generated_answer=qr.generated_answer,
                        ground_truth={'ids':tc.expected_chunk_ids} if tc.expected_chunk_ids else None,
                        reference_answer=tc.reference_answer)
                    if not metrics: raise ValueError('Evaluator produced no scores')
                    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
                        raise ValueError('Invalid metric score')
                    qr.metrics.update(metrics)
                    if isinstance(getattr(self.evaluator, 'last_errors', None), list) and self.evaluator.last_errors:
                        raise RuntimeError('Partial evaluator failure')
            finally: qr.evaluation_ms=(time.perf_counter()-tick)*1000
        except Exception as exc:
            qr.status='error'; qr.error_stage=stage; qr.error_type=type(exc).__name__
            # 原始接口报错可能包含密钥，只记录失败阶段和异常类型。
            if not qr.elapsed_ms: qr.elapsed_ms=(time.perf_counter()-start)*1000-qr.evaluation_ms
        return qr

    def _retrieve(self,query,top_k,collection):
        """输入问题、返回数量和知识库，使用已绑定知识库的 hybrid_search.search 检索并可选重排；返回片段列表。检索或重排降级会报错，避免把降级结果当正常基线。"""
        if self.hybrid_search is None: raise ValueError('HybridSearch is required')
        rerank=self.reranker is not None and getattr(self.reranker,'is_enabled',False)
        result=self.hybrid_search.search(query=query,top_k=top_k*2 if rerank else top_k,return_details=True)
        if getattr(result,'used_fallback',False) is True:
            raise RuntimeError('Retrieval degraded; cannot score as the configured baseline')
        chunks=result if isinstance(result,list) else result.results
        if rerank:
            result=self.reranker.rerank(query=query,results=chunks,top_k=top_k)
            if getattr(result,'used_fallback',False) is True: raise RuntimeError('Rerank failed')
            chunks=result.results
        return chunks[:top_k]

    def _generate_answer(self,query,chunks):
        """输入问题和证据片段，调用配置的 answer_generator；返回生成结果，未配置生成器时返回 None。"""
        return self.answer_generator(query,chunks) if self.answer_generator else None

    @staticmethod
    def _text(chunk):
        """输入字符串、字典或片段对象，统一取出正文并返回字符串。"""
        if isinstance(chunk,str): return chunk
        return chunk.get('text','') if isinstance(chunk,dict) else chunk.text

    @staticmethod
    def _get_chunk_id(chunk):
        """输入字符串、字典或片段对象，统一取出片段 ID 并返回字符串。"""
        if isinstance(chunk,str): return chunk
        if isinstance(chunk,dict): return str(chunk.get('chunk_id',chunk.get('id','')))
        return str(getattr(chunk,'chunk_id',getattr(chunk,'id','')))

    @staticmethod
    def _aggregate_metrics(results):
        """输入逐题结果列表，对每项已有分数计算平均值并返回字典；缺失指标不计入该均值，阅读时必须同时检查覆盖题数。"""
        keys={k for row in results for k in row.metrics}
        return {k:sum(r.metrics[k] for r in results if k in r.metrics)/sum(k in r.metrics for r in results) for k in keys}
