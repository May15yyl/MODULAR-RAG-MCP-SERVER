"""清理查询，提取过滤条件，并通过 jieba 分词生成检索关键词。
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Set

import jieba

from src.types import ProcessedQuery


# 默认中文停用词
CHINESE_STOPWORDS: Set[str] = {
    # 疑问词
    "如何", "怎么", "怎样", "什么", "哪个", "哪些", "为什么", "为何",
    "谁", "多少", "几", "是否", "能否", "可否",
    # 助词
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    # 介词/连词
    "在", "于", "和", "与", "或", "及", "并", "而", "但", "但是",
    "因为", "所以", "如果", "那么", "虽然", "然而",
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    "这个", "那个", "这些", "那些", "这里", "那里",
    # 副词
    "很", "非常", "特别", "更", "最", "都", "也", "还", "又", "再",
    "已", "已经", "正在", "将", "会", "能", "可以", "应该", "必须",
    # 动词(通用)
    "是", "有", "做", "进行", "使用", "通过",
    # 量词
    "个", "种", "类",
    # 标点等
    "？", "。", "！", "，", "、",
}

# 默认英文停用词
ENGLISH_STOPWORDS: Set[str] = {
    # 冠词
    "a", "an", "the",
    # 介词
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "about", "through", "between", "after", "before",
    # 连词
    "and", "or", "but", "if", "then", "because", "while", "although",
    # 代词
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose",
    # 助动词
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can",
    # 常用动词
    "get", "use", "make",
    # 疑问词
    "how", "why", "when", "where",
    # 其他词
    "not", "no", "yes", "so", "very", "just", "also", "too",
}

# 合并中英文默认停用词
DEFAULT_STOPWORDS: Set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS

# 过滤条件格式：key:value
FILTER_PATTERN: Pattern = re.compile(r'(\w+):([^\s]+)')


@dataclass
class QueryProcessorConfig:
    """查询处理配置：停用词、关键词长度和数量限制，以及过滤语法开关。
    """
    stopwords: Set[str] = field(default_factory=lambda: DEFAULT_STOPWORDS.copy())
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True


class QueryProcessor:
    """清理查询，提取过滤条件，并通过 jieba 分词生成检索关键词。
    """

    def __init__(self, config: Optional[QueryProcessorConfig] = None):
        """保存传入配置，未传配置时创建 QueryProcessorConfig。 初始化实例，无返回值。

        输入：
            config：本组件配置。
        """
        self.config = config or QueryProcessorConfig()

    def process(self, query: str) -> ProcessedQuery:
        """清理查询空白，提取 key:value 过滤条件，经 jieba 分词并过滤关键词，返回 ProcessedQuery；空查询返回空关键词和条件。

        输入：
            query：用户查询。

        主要调用：self._normalize、self._extract_filters、self._tokenize、self._filter_keywords。
        """
        if not query or not query.strip():
            return ProcessedQuery(
                original_query=query or "",
                keywords=[],
                filters={}
            )

        # 统一查询空白字符
        normalized = self._normalize(query)

        # 从查询提取过滤条件，例如 collection:docs
        filters, query_without_filters = self._extract_filters(normalized)

        # 分词并提取关键词
        tokens = self._tokenize(query_without_filters)

        # 过滤停用词并应用长度与数量限制
        keywords = self._filter_keywords(tokens)

        return ProcessedQuery(
            original_query=query,
            keywords=keywords,
            filters=filters
        )

    def _normalize(self, query: str) -> str:
        """调用 split 和 join 去除首尾空白并将连续空白合并为一个空格，返回查询字符串。

        输入：
            query：用户查询。
        """
        # 去除首尾空白并合并连续空白
        normalized = " ".join(query.split())
        return normalized

    def _extract_filters(self, query: str) -> tuple[Dict[str, Any], str]:
        """用 FILTER_PATTERN 识别 key:value，统一常见字段别名并拆分标签，返回过滤字典和移除条件后的文本；关闭解析时保留原文。

        输入：
            query：用户查询。
        """
        if not self.config.enable_filter_parsing:
            return {}, query

        filters: Dict[str, Any] = {}

        # 找出所有过滤条件
        matches = FILTER_PATTERN.findall(query)
        for key, value in matches:
            # 识别常用过滤字段别名
            key_lower = key.lower()
            if key_lower in ("collection", "col", "c"):
                filters["collection"] = value
            elif key_lower in ("type", "doc_type", "t"):
                filters["doc_type"] = value
            elif key_lower in ("source", "src", "s"):
                filters["source_path"] = value
            elif key_lower in ("tag", "tags"):
                # 标签可以用逗号分隔
                if "tags" not in filters:
                    filters["tags"] = []
                filters["tags"].extend(value.split(","))
            else:
                # 保留其他过滤字段
                filters[key] = value

        # 从查询文本中移除过滤条件
        query_without_filters = FILTER_PATTERN.sub("", query).strip()
        query_without_filters = " ".join(query_without_filters.split())

        return filters, query_without_filters

    def _tokenize(self, text: str) -> List[str]:
        """调用 jieba.lcut 分词，去掉空白与纯标点，返回中英文词列表。

        输入：
            text：待处理正文。

        主要调用：jieba.lcut。
        """
        tokens: List[str] = []

        # 使用 jieba 分词，切分中文并保留英文单词
        raw_tokens = jieba.lcut(text)

        for token in raw_tokens:
            token = token.strip()
            if not token:
                continue
            # 跳过纯标点或空白
            if re.fullmatch(r'[\s\W]+', token, re.UNICODE):
                continue
            tokens.append(token)

        return tokens

    def _filter_keywords(self, tokens: List[str]) -> List[str]:
        """去除停用词和过短词，按小写形式去重但保留原始写法，按配置截取数量后返回关键词列表。

        输入：
            tokens：分词后的词列表。
        """
        seen: Set[str] = set()
        keywords: List[str] = []

        for token in tokens:
            # 转为小写以便比较
            token_lower = token.lower()

            # 跳过已出现的词，去重时不区分大小写
            if token_lower in seen:
                continue

            # 同时按原词和小写形式检查停用词
            if token in self.config.stopwords or token_lower in self.config.stopwords:
                continue

            # 跳过过短词
            if len(token) < self.config.min_keyword_length:
                continue

            # 保留关键词的原始大小写
            seen.add(token_lower)
            keywords.append(token)

            # 达到数量上限时停止
            if len(keywords) >= self.config.max_keywords:
                break

        return keywords

    def add_stopwords(self, words: Set[str]) -> None:
        """将 words 合并进配置的停用词集合，原地更新，无返回值。

        输入：
            words：待增删的词集合。
        """
        self.config.stopwords.update(words)

    def remove_stopwords(self, words: Set[str]) -> None:
        """从配置的停用词集合中移除 words，原地更新，无返回值。

        输入：
            words：待增删的词集合。
        """
        self.config.stopwords -= words


def create_query_processor(
    stopwords: Optional[Set[str]] = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True
) -> QueryProcessor:
    """用停用词、最小词长、最大词数和过滤语法开关构造配置，返回 QueryProcessor。

    输入：
        stopwords：自定义停用词集合。
        min_keyword_length：关键词最小长度。
        max_keywords：最多保留的关键词数。
        enable_filter_parsing：是否解析查询中的过滤语法。
    """
    config = QueryProcessorConfig(
        stopwords=stopwords if stopwords is not None else DEFAULT_STOPWORDS.copy(),
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing
    )
    return QueryProcessor(config)
