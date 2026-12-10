"""运行单次检索加回答生成的评估，保存可复查的报告，失败题也会保留下来。"""
import argparse, contextlib, hashlib, importlib.metadata, json, os, sys, time
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

def fingerprint_collection(collection):
    """计算知识库内容指纹。输入集合名；读取 Chroma 中的片段 ID 与正文，排序后计算 SHA-256；返回指纹和片段 ID 集合，供评估前检查数据是否变化。"""
    from src.settings import load_settings, resolve_path
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    s=load_settings()
    data=chromadb.PersistentClient(path=str(resolve_path(s.vector_store.persist_directory)),settings=ChromaSettings(anonymized_telemetry=False,allow_reset=True)).get_collection(collection).get(include=['documents'])
    pairs=sorted(zip(data['ids'],data['documents']))
    return hashlib.sha256(json.dumps(pairs,ensure_ascii=False).encode()).hexdigest(),set(data['ids'])

def main():
    """执行命令行评估。输入来自命令行参数、配置和题集；调用 build_retrieval 组装检索，再由 EvalRunner.run_cases 逐题运行；输出 JSON 报告文件及退出码，真实执行会调用模型并产生用量。"""
    p=argparse.ArgumentParser(description='A baseline: one hybrid retrieval, grounded generation, explicit failures')
    p.add_argument('--test-set',default='config/evaluation/baseline_a_dev.json')
    p.add_argument('--collection')
    p.add_argument('--top-k',type=int,default=3)
    p.add_argument('--evaluator',choices=['custom','ragas'],default='custom')
    p.add_argument('--metrics',nargs='+')
    p.add_argument('--retrieval-only',action='store_true')
    p.add_argument('--no-search',action='store_true',help='Deprecated: mock retrieval is not an evaluation baseline')
    p.add_argument('--max-context-chars',type=int,default=8000)
    p.add_argument('--max-tokens',type=int,default=1024)
    p.add_argument('--limit',type=int,help='First N cases for a labelled smoke run')
    p.add_argument('--output')
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    if args.no_search: p.error('--no-search cannot produce a valid benchmark; use unit tests for mocks')
    if min(args.top_k,args.max_context_chars,args.max_tokens)<1: p.error('Budgets must be positive')
    if args.limit is not None and args.limit<1: p.error('--limit must be positive')
    if args.evaluator=='ragas' and args.retrieval_only: p.error('Ragas needs real answers')
    output=Path(args.output) if args.output else ROOT/'logs/evaluation'/time.strftime('baseline-a-%Y%m%d-%H%M%S.json')
    if not output.is_absolute(): output=ROOT/output
    if output.exists(): p.error('Output exists; choose a new report filename. No API requests were made.')
    os.environ.setdefault('RAGAS_DO_NOT_TRACK','true')
    test_path=Path(args.test_set)
    if not test_path.is_absolute(): test_path=ROOT/test_path
    # 使用 --json 时，标准输出只保留可供程序解析的结果。
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from src.settings import load_settings, EvaluationSettings
            from src.evaluation.runner import EvalRunner, load_test_set
            from src.generation.answer_generator import GroundedAnswerGenerator
            from src.evaluation.evaluators.evaluator_factory import EvaluatorFactory
            from src.bootstrap import build_retrieval
            s=load_settings()
            # 固定 A 基线：一次混合检索，不重排，也不让模型改写问题。
            s=replace(s,rerank=replace(s.rerank,enabled=False),llm=replace(s.llm,temperature=0))
            raw=json.loads(test_path.read_text(encoding='utf-8'))
            collection=args.collection or raw.get('collection') or 'default'
            corpus_hash,ids=fingerprint_collection(collection)
            if raw.get('corpus_sha256') and raw['corpus_sha256']!=corpus_hash:
                raise ValueError('Corpus changed: rebuild and version annotations before comparing runs')
            if raw.get('collection') and raw['collection']!=collection:
                raise ValueError('Dataset belongs to another collection')
            cases=load_test_set(test_path)
            if args.limit: cases=cases[:args.limit]
            if not cases: raise ValueError('Empty test set')
            for tc in cases:
                if tc.answerable is not False and not tc.expected_chunk_ids:
                    raise ValueError('Missing expected_chunk_ids: annotate answerable cases first')
                if not set(tc.expected_chunk_ids)<=ids: raise ValueError('Stale chunk IDs in annotations')
                if any(not g or not set(g)<=ids for g in tc.evidence_groups): raise ValueError('Invalid evidence groups')
                if tc.answerable is False and (tc.expected_chunk_ids or tc.evidence_groups): raise ValueError('Unanswerable case has evidence labels')
                if args.metrics and 'factual_correctness' in args.metrics and not tc.reference_answer:
                    raise ValueError('Reference answer required for correctness scoring')
            metrics=args.metrics or (['hit_rate','mrr'] if args.evaluator=='custom' else ['faithfulness','answer_relevancy','context_precision'])
            s=replace(s,evaluation=EvaluationSettings(enabled=True,provider=args.evaluator,metrics=metrics))
            evaluator=EvaluatorFactory.create(s)
            search=build_retrieval(s,collection).hybrid_search
            generator=None if args.retrieval_only else GroundedAnswerGenerator(s,args.max_context_chars,args.max_tokens)
            runner=EvalRunner(settings=s,hybrid_search=search,evaluator=evaluator,answer_generator=generator)
            def show_progress(completed, total, row):
                print(f'{completed}/{total} {row.case_id}: {row.status} {row.error_stage or ""}',file=sys.stderr,flush=True)

            report=runner.run_cases(cases,args.top_k,collection,
                                    test_set_path=test_path,on_progress=show_progress)
            report.metadata={'baseline':'A-single-hybrid-retrieval','split':raw.get('split','unspecified'),
                'collection':collection,'top_k':args.top_k,'rerank':False,
                'max_context_chars':args.max_context_chars,'max_tokens':args.max_tokens,
                'llm':{'provider':s.llm.provider,'model':s.llm.model,'temperature':0},
                'embedding':{'provider':s.embedding.provider,'model':s.embedding.model,'dimensions':s.embedding.dimensions},
                'retrieval':{'dense_top_k':s.retrieval.dense_top_k,'sparse_top_k':s.retrieval.sparse_top_k,'rrf_k':s.retrieval.rrf_k},
                'dataset_sha256':hashlib.sha256(test_path.read_bytes()).hexdigest(),'corpus_sha256':corpus_hash,
                'prompt_sha256':generator.prompt_hash if generator else None,
                'generation_enabled':generator is not None,'case_count':len(cases),
                'versions':{k:importlib.metadata.version(k) for k in ['ragas','openai','chromadb']},
                'metric_notes':{'citation_id_validity':'Checks citation IDs only, NOT semantic support or factual accuracy.',
                    'abstention_correct':'Compares declared abstention with answerability label, NOT answer correctness.'}}
            # 计算评估代码指纹，方便复查版本；不把配置或密钥纳入。
            source_files=[ROOT/'scripts/evaluate.py',*sorted((ROOT/'src/evaluation').rglob('*.py')),*sorted((ROOT/'src/generation').glob('*.py'))]
            report.metadata['created_at_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
            report.metadata['generation_usage_totals']={k:sum(r.usage.get(k,0) or 0 for r in report.query_results) for k in ('prompt_tokens','completion_tokens','total_tokens')}
            report.metadata['usage_scope']='Generation only; excludes embedding and judge calls; no monetary cost inferred.'
            report.metadata['code_sha256']=hashlib.sha256(b''.join(f.read_bytes() for f in source_files)).hexdigest()
            data=report.to_dict()
            output.parent.mkdir(parents=True,exist_ok=True)
            with output.open('x',encoding='utf-8') as handle: json.dump(data,handle,ensure_ascii=False,indent=2)
        if args.json: print(json.dumps(data,ensure_ascii=False))
        else:
            print(f"Report: {output}\nCases: {data['query_count']}; failures: {data['failed_queries']}")
            print(json.dumps(data['metric_statistics'],ensure_ascii=False,indent=2))
        return 1 if data['failed_queries'] else 0
    except Exception as exc:
        # 配置错误可以说明原因；不要输出 SDK 原始报错或密钥。
        detail=str(exc) if isinstance(exc,(ValueError,FileNotFoundError,FileExistsError)) else type(exc).__name__
        print('Evaluation stopped: '+detail,file=sys.stderr)
        return 2

if __name__=='__main__': sys.exit(main())
