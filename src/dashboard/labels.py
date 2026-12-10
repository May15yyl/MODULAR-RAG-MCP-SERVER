"""Chinese display labels; internal config and trace keys remain unchanged."""
LABELS = {
    "LLM": "语言模型", "Embedding": "向量模型", "Vector Store": "向量数据库",
    "Retrieval": "混合检索", "Reranker": "重排序", "Vision LLM": "图片理解",
    "Ingestion": "文档导入", "hybrid": "混合检索", "disabled": "未启用",
    "dense + sparse + RRF": "向量检索 + 关键词检索 + RRF 融合",
    "recursive": "递归切分", "temperature": "随机性", "max_tokens": "最大输出长度",
    "dimensions": "向量维度", "persist_directory": "存储目录",
    "dense_top_k": "向量召回数量", "sparse_top_k": "关键词召回数量",
    "fusion_top_k": "融合结果数量", "enabled": "是否启用", "top_k": "返回数量",
    "chunk_size": "片段长度", "chunk_overlap": "重叠长度", "batch_size": "每批数量",
    "max_image_size": "图片尺寸上限", "load": "读取文档", "split": "切分文本",
    "transform": "优化文本", "embed": "生成向量", "upsert": "存入数据库",
    "query_processing": "问题处理", "dense_retrieval": "向量检索",
    "sparse_retrieval": "关键词检索", "fusion": "结果融合", "rerank": "重排序",
    "custom": "自定义指标", "ragas": "Ragas 模型评估", "composite": "组合评估",
    "hit_rate": "命中率", "mrr": "平均倒数排名（MRR）", "faithfulness": "忠实度",
    "answer_relevancy": "回答相关性", "context_precision": "上下文精确率",
    "context_recall": "上下文召回率", "rule": "规则处理", "llm": "语言模型",
}

def zh_label(value):
    if isinstance(value, bool):
        return "是" if value else "否"
    return LABELS.get(value, value) if isinstance(value, str) else value
