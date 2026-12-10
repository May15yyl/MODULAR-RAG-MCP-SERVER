from types import SimpleNamespace
from unittest.mock import Mock
import json
import pytest
from src.types import RetrievalResult
from src.evaluation.evaluators.custom_evaluator import CustomEvaluator
from src.evaluation.runner import EvalRunner, GoldenTestCase, EvalReport
from src.generation.answer_generator import GroundedAnswerGenerator

def chunk(cid='c1'): return RetrievalResult(chunk_id=cid,score=1.0,text='Evidence text')
def search(): return Mock(search=Mock(return_value=[chunk()]))
def case(**kw): return GoldenTestCase(query='q',expected_chunk_ids=['c1'],answerable=True,**kw)

def test_real_retrieval_objects_and_empty_results():
    e=CustomEvaluator()
    assert e.evaluate('q',[chunk('other'),chunk()],ground_truth=['c1'])=={'hit_rate':1.,'mrr':.5}
    assert e.evaluate('q',[],ground_truth=['c1'])=={'hit_rate':0.,'mrr':0.}
    with pytest.raises(ValueError,match='labels'): e.evaluate('q',[chunk()],ground_truth=[])

def test_missing_labels_does_not_call_search():
    s=search(); row=EvalRunner(hybrid_search=s,evaluator=CustomEvaluator())._evaluate_single(GoldenTestCase(query='q'))
    assert row.error_stage=='validation'
    s.search.assert_not_called()

def test_retrieval_and_generation_failures_are_separate():
    s=search(); s.search.side_effect=RuntimeError('private SDK body')
    r=EvalRunner(hybrid_search=s,evaluator=CustomEvaluator())._evaluate_single(case())
    assert r.error_stage=='retrieval' and r.metrics=={}
    g=Mock(side_effect=RuntimeError('private SDK body'))
    r=EvalRunner(hybrid_search=search(),evaluator=CustomEvaluator(),answer_generator=g)._evaluate_single(case())
    assert r.error_stage=='generation' and r.generated_answer is None
    assert 'private' not in json.dumps(EvalReport(query_results=[r]).to_dict())

def test_no_fake_answer_or_fake_search():
    r=EvalRunner(hybrid_search=search(),evaluator=CustomEvaluator())._evaluate_single(case())
    assert r.status=='ok' and r.generated_answer is None
    r=EvalRunner(evaluator=CustomEvaluator())._evaluate_single(case())
    assert r.error_stage=='retrieval'

def test_failed_score_remains_in_denominator():
    ok=EvalRunner(hybrid_search=search(),evaluator=CustomEvaluator())._evaluate_single(case())
    bad=EvalRunner(evaluator=CustomEvaluator())._evaluate_single(case())
    report=EvalReport(query_results=[ok,bad]).to_dict()
    assert report['failed_queries']==1
    stats=report['metric_statistics']['hit_rate']
    assert stats['scored_count']==1 and stats['eligible_count']==2
    assert stats['mean_on_scored']==1 and stats['lower_bound_missing_as_zero']==.5

def test_no_answer_labels_excluded_from_retrieval_denominator():
    g=Mock(return_value={'answer':'资料不足','abstained':True,'usage':{}})
    r=EvalRunner(hybrid_search=search(),evaluator=CustomEvaluator(),answer_generator=g)._evaluate_single(GoldenTestCase(query='q',answerable=False))
    assert r.status=='ok' and 'hit_rate' not in r.metrics
    assert r.metrics['abstention_correct']==1

def test_reference_answer_reaches_judge_and_latency_is_separate():
    judge=Mock(); judge.requires_relevance_labels=False
    judge.evaluate.return_value={'factual_correctness':.8}
    r=EvalRunner(hybrid_search=search(),evaluator=judge,answer_generator=lambda q,c:'answer')._evaluate_single(case(reference_answer='reference'))
    assert judge.evaluate.call_args.kwargs['reference_answer']=='reference'
    assert r.status=='ok' and r.elapsed_ms >= r.retrieval_ms and r.evaluation_ms>=0

def test_failed_or_nan_judge_is_not_zero_or_success():
    judge=Mock(); judge.requires_relevance_labels=False; judge.evaluate.return_value={'x':float('nan')}
    r=EvalRunner(hybrid_search=search(),evaluator=judge)._evaluate_single(case())
    assert r.error_stage=='evaluation' and 'x' not in r.metrics

def test_evidence_groups_require_every_fact():
    r=EvalRunner(hybrid_search=search(),evaluator=CustomEvaluator())._evaluate_single(case(evidence_groups=[['c1'],['c2','c3']]))
    assert r.metrics['evidence_coverage']==.5 and r.metrics['all_evidence_found']==0

def test_generator_validates_citations_and_budget_without_reading_gold():
    llm=Mock(); llm.chat.return_value=SimpleNamespace(content='{"answer":"结论[C1]，另一结论[C9]", "abstained":false}',usage={'total_tokens':8},raw_response=None)
    g=GroundedAnswerGenerator(None,max_context_chars=5,llm=llm)
    result=g('q',[chunk()])
    assert result['citation_id_validity']==.5
    assert result['contexts'][0]['text']=='Evide'
    assert 'reference_answer' not in llm.chat.call_args.args[0][1].content
    llm.chat.return_value.content='not JSON'
    with pytest.raises(ValueError): g('q',[chunk()])

def test_degraded_retrieval_is_reported():
    s=search(); s.search.return_value=SimpleNamespace(used_fallback=True,results=[chunk()])
    r=EvalRunner(hybrid_search=s,evaluator=CustomEvaluator())._evaluate_single(case())
    assert r.error_stage=='retrieval'
