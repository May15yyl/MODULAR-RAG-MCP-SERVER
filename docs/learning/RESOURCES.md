# Modular RAG 学习资源

## Knowledge

- [入库主流程](../../src/ingestion/pipeline.py)：项目实现的一手来源。用于核对文件检查、解析、分块、加工、编码和存储的真实顺序。
- [数据结构](../../src/types.py)：Document、Chunk、RetrievalResult 的字段与契约。用于学习模块之间传递什么。
- [混合检索](../../src/retrieval/hybrid_search.py)：查询处理、双路召回、降级、融合。用于定位检索失败和理解查询入口。
- [MCP 查询工具](../../src/mcp_server/tools/query_knowledge_hub.py)：execute 调用检索、可选重排、ResponseBuilder。用于区分协议响应和模型生成。
- [回答生成器](../../src/generation/answer_generator.py)：评估链路中的证据拼接和 llm.chat 调用。用于理解问题、证据和回答的关系。
- [RAG 原论文：Lewis et al.](https://arxiv.org/abs/2005.11401)：2026-12-03 核对摘要。介绍参数化模型与外部检索记忆的结合；第一课只推荐摘要，不要求读训练细节。本仓库不是该论文的完整复现。
- [本地评估报告](../evaluation-baseline-a.md)：了解现有 12 道开发题与评估边界；报告数值是既有记录，不当作新运行结果。

## Wisdom (Communities)

暂未选择社区。当前先通过项目代码与真实练习获取反馈；用户尚未表达社区参与偏好。

## Gaps

- [模块地图](reference/module-map.html)：用户确认的八个模块及调用边界，后续逐模块教学按此展开。
- [网页问答串联](../../src/dashboard/services/qa_service.py)：输入问题后如何组装检索、调用回答生成器并保存追踪。
- [第二课：模块如何配合](lessons/0002-module-walkthrough.html)：2026-12-05 的解析分块和实际问答例子。

- 深入学习 BM25、RRF 和重排前，补充并核对相应原始论文或官方实现资料。
- 需要用户完成练习，才能判断工程阅读能力和适合的下一课深度。
