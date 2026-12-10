"""通过 LangChain 递归字符切分器，按分隔符优先级切分文本。
"""

from __future__ import annotations

from typing import Any, List, Optional

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore[misc, assignment]

from src.ingestion.chunking.splitters.base_splitter import BaseSplitter


class RecursiveSplitter(BaseSplitter):
    """通过 LangChain 递归字符切分器，按分隔符优先级切分文本。
    """

    DEFAULT_SEPARATORS = [
        "\n\n",  # 双换行：段落边界
        "\n",    # 单换行
        ". ",    # 句末标点
        "! ",
        "? ",
        "; ",
        ", ",
        " ",     # 空格
        "",      # 逐字符切分
    ]

    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """从设置和覆盖参数取得块大小、重叠和分隔符，校验后创建 LangChain 切分器。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            chunk_size：单块目标字符数。
            chunk_overlap：相邻块重叠字符数。
            separators：按优先级排列的分隔符。
            kwargs：扩展参数。
        """
        if RecursiveCharacterTextSplitter is None:
            raise ImportError(
                "langchain-text-splitters is not installed. "
                "Install it with: pip install langchain-text-splitters"
            )

        self.settings = settings

        # 读取设置，显式参数优先
        try:
            ingestion_config = settings.ingestion
            self.chunk_size = chunk_size if chunk_size is not None else ingestion_config.chunk_size
            self.chunk_overlap = chunk_overlap if chunk_overlap is not None else ingestion_config.chunk_overlap
        except AttributeError as e:
            raise ValueError(
                "Missing ingestion configuration in settings. "
                "Expected settings.ingestion.chunk_size and settings.ingestion.chunk_overlap"
            ) from e

        # 检查配置是否合法
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got: {self.chunk_size}")

        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be a non-negative integer, got: {self.chunk_overlap}")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        self.separators = separators if separators is not None else self.DEFAULT_SEPARATORS

        # 初始化 LangChain 切分器
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
            **kwargs,
        )

    def split_text(
        self,
        text: str,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[str]:
        """沿段落、换行等边界切文本，过长的部分再用更细的分隔符拆开。

        输入：text 是非空字符串；trace 是保留的追踪参数，当前不在这里记录阶段。
        输出：字符串列表，每项是一段切分后的正文。
        关键调用：validate_text 检查输入，LangChain 的 _splitter.split_text 执行切分，
        validate_chunks 检查结果。长度按字符数计算；重叠受自然边界影响，不保证恰好等于配置值。
        这里不根据主题含义判断边界，也不调用大模型。"""
        # 检查输入
        self.validate_text(text)

        try:
            # 执行文本切分
            chunks = self._splitter.split_text(text)

            # 处理短文本导致 LangChain 返回空列表的情况
            if not chunks:
                chunks = [text]

            # 检查输出
            self.validate_chunks(chunks)

            return chunks

        except Exception as e:
            # 为 LangChain 异常补充切分上下文
            raise RuntimeError(
                f"RecursiveSplitter failed to split text: {e}. "
                f"Text length: {len(text)}, chunk_size: {self.chunk_size}, "
                f"chunk_overlap: {self.chunk_overlap}"
            ) from e
