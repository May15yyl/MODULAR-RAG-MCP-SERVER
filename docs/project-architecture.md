# 项目架构与目录导航

2026-12-04：按批准方案迁移源码；验证结果与限制见 architecture-validation.md。

## 目录结构

```text
src/
├── bootstrap.py                  # CLI/MCP/Dashboard 共享检索组装
├── settings.py                   # 配置、项目根路径
├── types.py                      # Document、Chunk、RetrievalResult
├── ingestion/
│   ├── pipeline.py               # 入库总流程、文档状态
│   ├── document_manager.py
│   ├── loading/                  # PDF 解析、文件检查
│   ├── chunking/                 # 片段 ID、来源与图片关联
│   │   └── splitters/            # 分块策略及工厂
│   ├── transforms/               # 文本整理、元数据、图片描述
│   ├── encoding/                 # 业务批处理、Dense/Sparse 编码
│   └── storage/                  # 向量写入协调
├── retrieval/                    # 查询处理、双路召回、RRF
│   └── reranking/                # 重排协调与不同实现
├── generation/
│   └── answer_generator.py       # 问题 + 证据 → 带引用答案
├── evaluation/
│   ├── runner.py                 # 评估执行、进度与汇总
│   └── evaluators/               # Base、Custom、Ragas、Composite
├── providers/
│   ├── llm/                      # 模型接口、工厂、实现
│   ├── embedding/
│   └── storage/                  # BM25、图片索引
│       └── vector_store/         # Chroma、存储接口与工厂
├── mcp_server/
│   ├── server.py
│   ├── protocol_handler.py
│   ├── tools/
│   └── response/                 # MCP 片段、引用与图片格式
├── dashboard/                    # Streamlit app、pages、services
└── observability/
    ├── logger.py
    └── trace/

scripts/                          # ingest/query/evaluate/start_dashboard
config/                           # 模型配置、提示词、测试题集
tests/                            # unit/integration/e2e
docs/
├── project-architecture.md        # 本文
├── architecture-simplification-design.md
├── architecture-validation.md    # 验证记录
└── learning/                     # 课程、速查、学习记录和共用资源
data/                             # 持久化索引和图片
logs/                             # 日志与评估报告
main.py                           # 委托真实 MCP 入口
```

## 调用关系

```mermaid
flowchart TD
  A[CLI / MCP / Dashboard] -.获取所需对象.-> B[bootstrap]
  A --> I[ingestion]
  A --> R[retrieval]
  A --> E[evaluation]
  E --> R
  E --> G[generation]
  I --> P[providers]
  R --> P
  G --> P
  I -.记录.-> O[observability]
  R -.记录.-> O
  E -.记录.-> O
```

bootstrap 只统一检索对象的创建和连接，不执行查询，不一次加载所有模型，也不引入跨集合的全局可变实例。入库由 pipeline 组织，评估由 runner 组织检索、生成与评分。

## 从哪里开始读

| 想修改什么 | 入口 |
|---|---|
| 检索依赖怎样连接 | [bootstrap](../src/bootstrap.py) |
| PDF 到索引的完整流程 | [pipeline](../src/ingestion/pipeline.py) |
| 分块及来源 | [document_chunker](../src/ingestion/chunking/document_chunker.py) |
| 批次失败处理 | [batch_processor](../src/ingestion/encoding/batch_processor.py) |
| 召回与融合 | [hybrid_search](../src/retrieval/hybrid_search.py) |
| 生成提示词与证据预算 | [answer_generator](../src/generation/answer_generator.py) |
| 评估执行与失败统计 | [runner](../src/evaluation/runner.py) |

## 行为约定

- CLI 和 MCP 查询返回检索结果；评估默认检索后生成答案，`--retrieval-only` 只测检索。
- 保留入口各自的 Top-K、重排和降级策略。评估 A 关闭重排，降级不能算成功基线。
- 编码任一批次失败即停止整份文档，全部编码通过校验后才写索引。模型实现为适配请求限制的内部拆批可以保留。
- 存储失败停止后续步骤、记录失败，不自动回滚，因此可能留下部分可查询的数据。支持同内容、同集合、同配置重试；不承诺跨索引事务或文档更新后的旧片段自动清理。
- 保留可替换模型、分块策略、图片描述与追踪；历史评估报告不改写。

## 旧位置 → 新位置

| 旧位置 | 新位置 |
|---|---|
| src/core/query_engine | src/retrieval |
| src/core/settings.py、types.py | src/settings.py、src/types.py |
| src/core/response | src/mcp_server/response |
| src/core/trace | src/observability/trace |
| src/observability/evaluation | 拆入 generation、evaluation |
| src/libs/evaluator | src/evaluation/evaluators |
| src/libs/llm、embedding、vector_store | src/providers 下对应目录 |
| src/libs/loader、splitter | src/ingestion/loading、chunking/splitters |
| src/libs/reranker | src/retrieval/reranking |
| src/observability/dashboard | src/dashboard |
| 根目录教学材料 | docs/learning |

工程内导入同步更新；外部代码若直接导入旧 Python 路径，需要按本表更新。MCP 工具名称与 CLI 参数保留。

## 启动

```powershell
.\.venv\Scripts\python.exe scripts/start_dashboard.py
.\.venv\Scripts\python.exe scripts/query.py --query "你的问题" --collection demo_zh
.\.venv\Scripts\python.exe scripts/evaluate.py --retrieval-only
.\.venv\Scripts\python.exe -m src.mcp_server.server
```
