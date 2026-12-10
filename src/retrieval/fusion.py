"""按各路结果的排名累计 RRF 分数，合并和排序检索结果。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.types import RetrievalResult

logger = logging.getLogger(__name__)


class RRFFusion:
    """按各路结果的排名累计 RRF 分数，合并和排序检索结果。
    """

    # RRF 默认平滑常数
    DEFAULT_K = 60

    def __init__(self, k: int = DEFAULT_K) -> None:
        """保存 RRF 平滑常数 k；类型或取值不合法时抛出 ValueError。 初始化实例，无返回值。

        输入：
            k：RRF 平滑常数。
        """
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")

        self.k = k
        logger.info(f"RRFFusion initialized with k={k}")

    def fuse(
        self,
        ranking_lists: List[List[RetrievalResult]],
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """按各路结果中的名次累计 1/(k+rank)，按块 ID 合并后返回 RRF 分数降序结果；同分按 ID 排序，可限制 top_k。

        输入：
            ranking_lists：各路已排序检索结果。
            top_k：最多返回的结果数量。
            trace：可选追踪对象。
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")

        # 剔除空结果列表
        non_empty_lists = [lst for lst in ranking_lists if lst]

        if not non_empty_lists:
            logger.debug("All ranking lists are empty, returning empty result")
            return []

        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"sizes {[len(lst) for lst in non_empty_lists]}"
        )

        # 步骤 1：为每个不同文本块累计 RRF 分数
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, RetrievalResult] = {}  # 保留文本和元数据

        for list_idx, ranking_list in enumerate(non_empty_lists):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id

                # 计算该名次的 RRF 分数：1 / (k + rank)
                rrf_contribution = 1.0 / (self.k + rank)

                # 累加分数
                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    # 保留首次出现时的文本和元数据
                    chunk_data[chunk_id] = result

                rrf_scores[chunk_id] += rrf_contribution

        logger.debug(f"Computed RRF scores for {len(rrf_scores)} unique chunks")

        # 步骤 2：创建带 RRF 分数的合并结果
        fused_results = []
        for chunk_id, rrf_score in rrf_scores.items():
            original = chunk_data[chunk_id]
            fused_results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    score=rrf_score,
                    text=original.text,
                    metadata=original.metadata.copy(),
                )
            )

        # 步骤 3：按分数降序排列，同分时按 chunk_id 保持稳定顺序
        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))

        # 步骤 4：若指定 top_k，则截取结果
        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]

        logger.debug(
            f"Fusion complete: {len(fused_results)} results "
            f"(top_k={top_k if top_k else 'all'})"
        )

        return fused_results

    def fuse_with_weights(
        self,
        ranking_lists: List[List[RetrievalResult]],
        weights: Optional[List[float]] = None,
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
    ) -> List[RetrievalResult]:
        """给各路名次分数乘以对应权重再累加，按块 ID 合并并排序，返回最多 top_k 个结果；检查权重数量与取值。

        输入：
            ranking_lists：各路已排序检索结果。
            weights：各路结果对应的权重。
            top_k：最多返回的结果数量。
            trace：可选追踪对象。
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")

        # 默认各路权重相同
        if weights is None:
            weights = [1.0] * len(ranking_lists)

        if len(weights) != len(ranking_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match "
                f"ranking_lists length ({len(ranking_lists)})"
            )

        # 检查权重
        for i, w in enumerate(weights):
            if not isinstance(w, (int, float)) or w < 0:
                raise ValueError(f"Weight at index {i} must be non-negative, got {w}")

        # 剔除空列表，并同步保留对应权重
        filtered = [
            (lst, w) for lst, w in zip(ranking_lists, weights) if lst
        ]

        if not filtered:
            logger.debug("All ranking lists are empty, returning empty result")
            return []

        non_empty_lists, filtered_weights = zip(*filtered)

        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"weights={list(filtered_weights)}"
        )

        # 计算加权 RRF 分数
        rrf_scores: Dict[str, float] = {}
        chunk_data: Dict[str, RetrievalResult] = {}

        for list_idx, (ranking_list, weight) in enumerate(zip(non_empty_lists, filtered_weights)):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id

                # 计算当前名次的加权贡献
                rrf_contribution = weight * (1.0 / (self.k + rank))

                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    chunk_data[chunk_id] = result

                rrf_scores[chunk_id] += rrf_contribution

        # 创建并排序结果
        fused_results = [
            RetrievalResult(
                chunk_id=chunk_id,
                score=rrf_score,
                text=chunk_data[chunk_id].text,
                metadata=chunk_data[chunk_id].metadata.copy(),
            )
            for chunk_id, rrf_score in rrf_scores.items()
        ]

        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))

        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]

        return fused_results


def rrf_score(rank: int, k: int = RRFFusion.DEFAULT_K) -> float:
    """接收从 1 开始的名次 rank 和平滑常数 k，校验后返回 1/(k+rank) 分数。

    输入：
        rank：从 1 开始的名次。
        k：RRF 平滑常数。
    """
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"rank must be a positive integer, got {rank}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    return 1.0 / (k + rank)
