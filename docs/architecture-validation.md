# 架构精简实施验证

日期：2026-12-04。

## 已实施

- 共享检索组装迁入 src/bootstrap.py，CLI、MCP、Dashboard 共用；不改变各入口既有 Top-K、重排和降级策略。
- 回答生成迁入 generation，评估迁入 evaluation。EvalRunner.run_cases 统一循环、进度回调和报告聚合，脚本不再调用其私有步骤。
- 入库统一业务分批，任一批次失败立即停止整份文档；全部结果校验通过后才写索引。存储失败不回滚、允许重试。
- BM25 按精确片段 ID 更新，保存完整文档统计，重试不重复 postings，保留其他文档与零词项片段；旧索引仍可读取。
- 源码目录迁移，更新导入与启动路径；main.py 委托真实 MCP 入口，保持 stdout 协议纯净。
- 学习资料迁入 docs/learning；README、DEV_SPEC 与课程链接已更新。

## 验证结果

改动前单元测试：1208 通过、14 失败、1 跳过。

最终合并验证：**1326 通过、12 失败、1 跳过**。剩余 12 项均在改动前失败清单中；本次修改修复了原有两项批处理测试问题。完整输出：logs/architecture-final-tests.txt；基线输出：logs/architecture-baseline-tests.txt。

最终命令覆盖全部 unit，以及明确使用替身或临时存储的 hybrid_search、query_trace、ingestion_trace、chroma_store_roundtrip、mcp_server 集成测试和新增六页面 Dashboard 渲染测试。没有将需要真实模型的全部 E2E/集成测试当作已验证。

其他验证：

- 新增回归均先观察失败再实施修复，覆盖批次中断、Dense 成功后 Sparse 失败、形状与 ID 对齐、存储失败后重试、历史记录失败不掩盖原始错误。
- 共享组装使用真实临时 Chroma/BM25 与本地假向量模型，覆盖工作目录变化、集合隔离和索引更新可见性。
- 评估验证报告一致性、进度、失败记录、JSON/stderr 分离、指纹和输出防覆盖。
- src/scripts Python 语法解析通过；四个 CLI --help 从项目外目录启动通过。
- 教学 HTML 本地链接逐一校验通过；目录文档中文编码已检查。
- 保持仓库原有 CRLF 格式，以 cr-at-eol 配置执行 git diff --check 通过。
- 独立审阅发现评估页面重复创建重排器；已修复、补充回归并获得复审确认，无剩余实质发现。

测试环境修整：Chroma 测试由立即删除 TemporaryDirectory 改用 pytest tmp_path，避免 Windows 活跃文件句柄导致 teardown 错误；两个时间测试使用受控时钟，避免 Windows 单调时钟粒度造成偶发零耗时。这些调整不改变业务计时逻辑。

## 剩余基线失败

失败涉及 OpenAI/Azure Embedding 初始化测试、集合统计参数测试、PDF 图片契约、MCP 工具列表契约、两个分词用例和 TraceService 数据结构断言。逐项测试名称列于文末；没有通过删除或跳过它们隐藏失败。

## 测试误选造成的实际副作用

一次误选执行了 tests/integration/test_ingestion_pipeline.py，它读取真实配置。百炼连接失败，没有成功写入向量，但产生了以下变化：

- data/db/ingestion_history.db 中 simple.pdf、complex_technical_doc.pdf 的记录被标记 failed。simple.pdf 保留 setup_smoke 集合，complex_technical_doc.pdf 集合为空。
- 时间分别为 2026-12-04 16:26:37、16:26:32（Asia/Shanghai）。
- Chroma 数据库被构造器访问并更新，可能创建 test_complex_doc、test_skip、test_force 测试集合；未确认逐个集合的创建情况，不将其写为已证实。
- image_index.db 未发生该次修改。没有擅自删除或恢复历史记录、集合。

此后验证使用隔离临时存储或替身。真实模型链路未在本次重构中成功复测。

## 工作区与兼容性

未提交、合并或推送。保留用户原有模型配置与评估变更；没有重置工作区。改动前源码和文档备份在 C:/Users/27947/AppData/Local/Temp/rag-before-architecture-20261204.zip，不含 .env.local。

MCP 工具名、CLI 参数、数据路径保留；外部代码直接使用旧 Python 模块路径时需迁移。无跨索引原子性保证，失败期间部分数据可能可查询；文档内容或分块配置变化后的旧片段清理不在本轮重试契约内。

## 最终失败清单

```text
FAILED tests/unit/test_embedding_providers_smoke.py::TestOpenAIEmbedding::test_initialization_with_api_key
FAILED tests/unit/test_embedding_providers_smoke.py::TestOpenAIEmbedding::test_initialization_with_env_var
FAILED tests/unit/test_embedding_providers_smoke.py::TestOpenAIEmbedding::test_initialization_missing_api_key
FAILED tests/unit/test_embedding_providers_smoke.py::TestAzureEmbedding::test_initialization_with_env_vars
FAILED tests/unit/test_embedding_providers_smoke.py::TestAzureEmbedding::test_initialization_fallback_to_openai_env_var
FAILED tests/unit/test_embedding_providers_smoke.py::TestAzureEmbedding::test_initialization_missing_api_key
FAILED tests/unit/test_list_collections.py::TestExecuteMethod::test_execute_passes_include_stats
FAILED tests/unit/test_loader_pdf_contract.py::TestPdfConversionCore::test_pdf_with_images_structure
FAILED tests/unit/test_protocol_handler.py::TestServerProtocolHandlerIntegration::test_list_tools_returns_registered_tools
FAILED tests/unit/test_sparse_encoder.py::test_tokenize_handles_hyphens_and_underscores
FAILED tests/unit/test_sparse_encoder.py::test_tokenize_handles_numbers - Ass...
FAILED tests/unit/test_trace_service.py::TestTraceService::test_get_stage_timings
```
