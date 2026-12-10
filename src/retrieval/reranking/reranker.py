"""协调重排实现，转换检索结果格式，并按配置在失败时保留原顺序。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.types import RetrievalResult
from src.retrieval.reranking.base_reranker import BaseReranker, NoneReranker
from src.retrieval.reranking.reranker_factory import RerankerFactory

if TYPE_CHECKING:
    from src.settings import Settings

logger = logging.getLogger(__name__)


class RerankError(RuntimeError):
    """重排失败时向上层报告的异常。
    """


@dataclass
class RerankConfig:
    """重排数量、超时和失败回退等行为配置。
    """
    enabled: bool = True
    top_k: int = 5
    timeout: float = 30.0
    fallback_on_error: bool = True


@dataclass
class RerankResult:
    """重排后的结果列表及所用实现、回退状态和错误信息。
    """
    results: List[RetrievalResult] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: Optional[str] = None
    reranker_type: str = "none"
    original_order: Optional[List[RetrievalResult]] = None


class CoreReranker:
    """协调重排实现，转换检索结果格式，并按配置在失败时保留原顺序。
    """

    def __init__(
        self,
        settings: Settings,
        reranker: Optional[BaseReranker] = None,
        config: Optional[RerankConfig] = None,
    ) -> None:
        """读取重排配置，保存或通过工厂创建实现；初始化失败时使用保序实现，并记录实现类型。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            reranker：可注入的底层重排器。
            config：本组件配置。

        主要调用：self._get_reranker_type、self._extract_config、RerankerFactory.create。
        """
        self.settings = settings

        # 优先使用传入配置，否则从设置提取
        if config is not None:
            self.config = config
        else:
            self.config = self._extract_config(settings)

        # 初始化重排实现
        if reranker is not None:
            self._reranker = reranker
        elif not self.config.enabled:
            self._reranker = NoneReranker(settings=settings)
        else:
            try:
                self._reranker = RerankerFactory.create(settings)
            except Exception as e:
                logger.warning(f"Failed to create reranker, using NoneReranker: {e}")
                self._reranker = NoneReranker(settings=settings)

        # 确定重排类型，供结果报告使用
        self._reranker_type = self._get_reranker_type()

    def _extract_config(self, settings: Settings) -> RerankConfig:
        """从设置读取重排开关、候选数量和回退等参数，返回 RerankConfig。

        输入：
            settings：应用配置。
        """
        try:
            rerank_settings = settings.rerank
            return RerankConfig(
                enabled=bool(rerank_settings.enabled) if rerank_settings else False,
                top_k=int(rerank_settings.top_k) if rerank_settings and hasattr(rerank_settings, 'top_k') else 5,
                timeout=float(getattr(rerank_settings, 'timeout', 30.0)) if rerank_settings else 30.0,
                fallback_on_error=True,
            )
        except AttributeError:
            logger.warning("Missing rerank configuration, using defaults (disabled)")
            return RerankConfig(enabled=False)

    def _get_reranker_type(self) -> str:
        """根据当前实现类名返回重排类型名称，供结果和追踪记录使用。

        输入：无额外参数，使用实例保存的状态。
        """
        class_name = self._reranker.__class__.__name__
        if "LLM" in class_name:
            return "llm"
        elif "CrossEncoder" in class_name:
            return "cross_encoder"
        elif "None" in class_name:
            return "none"
        else:
            return class_name.lower()

    def _results_to_candidates(self, results: List[RetrievalResult]) -> List[Dict[str, Any]]:
        """将 RetrievalResult 转换为重排器候选字典并复制元数据，返回候选列表。

        输入：
            results：检索结果列表。
        """
        candidates = []
        for result in results:
            candidates.append({
                "id": result.chunk_id,
                "text": result.text,
                "score": result.score,
                "metadata": result.metadata.copy(),
            })
        return candidates

    def _candidates_to_results(
        self,
        candidates: List[Dict[str, Any]],
        original_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """将候选评分与原检索结果对齐，补入重排元数据，返回 RetrievalResult 列表。

        输入：
            candidates：待重排的候选字典列表。
            original_results：重排前的检索结果。
        """
        # 建立原始结果查找表
        id_to_original = {r.chunk_id: r for r in original_results}

        results = []
        for candidate in candidates:
            chunk_id = candidate["id"]

            # 读取原结果，或为新候选构造结果
            if chunk_id in id_to_original:
                original = id_to_original[chunk_id]
                # 创建带更新分数的结果对象
                rerank_score = candidate.get("rerank_score", candidate.get("score", 0.0))
                results.append(RetrievalResult(
                    chunk_id=original.chunk_id,
                    score=rerank_score,
                    text=original.text,
                    metadata={
                        **original.metadata,
                        "original_score": original.score,
                        "rerank_score": rerank_score,
                        "reranked": True,
                    },
                ))
            else:
                # 不在原结果中的候选直接按候选字段构造
                results.append(RetrievalResult(
                    chunk_id=chunk_id,
                    score=candidate.get("rerank_score", candidate.get("score", 0.0)),
                    text=candidate.get("text", ""),
                    metadata=candidate.get("metadata", {}),
                ))

        return results

    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: Optional[int] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> RerankResult:
        """将检索结果转换为候选并调用底层重排器，转换回结果后截取 top_k，返回 RerankResult；按配置在失败时保留原顺序或抛出 RerankError。

        输入：
            query：用户查询。
            results：检索结果列表。
            top_k：最多返回的结果数量。
            trace：可选追踪对象。
            kwargs：扩展参数。

        主要调用：self._results_to_candidates、self._reranker.rerank、self._candidates_to_results。
        """
        effective_top_k = top_k if top_k is not None else self.config.top_k

        # 空结果或单条结果直接返回
        if not results:
            return RerankResult(
                results=[],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        if len(results) == 1:
            return RerankResult(
                results=results[:],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        # 未启用重排时按原顺序截取前 top_k 条
        if not self.config.enabled or isinstance(self._reranker, NoneReranker):
            return RerankResult(
                results=results[:effective_top_k],
                used_fallback=False,
                reranker_type="none",
                original_order=results[:],
            )

        # 转换为重排器要求的候选格式
        candidates = self._results_to_candidates(results)

        # 尝试执行重排
        try:
            logger.debug(f"Reranking {len(candidates)} candidates with {self._reranker_type}")
            _t0 = time.monotonic()
            reranked_candidates = self._reranker.rerank(
                query=query,
                candidates=candidates,
                trace=trace,
                **kwargs,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0

            # 转回 RetrievalResult
            reranked_results = self._candidates_to_results(reranked_candidates, results)

            # 应用 top_k 数量限制
            final_results = reranked_results[:effective_top_k]

            logger.info(f"Reranking complete: {len(final_results)} results returned")

            if trace is not None:
                trace.record_stage("rerank", {
                    "method": self._reranker_type,
                    "provider": self._reranker_type,
                    "input_count": len(candidates),
                    "output_count": len(final_results),
                    "chunks": [
                        {
                            "chunk_id": r.chunk_id,
                            "score": round(r.score, 4),
                            "text": r.text or "",
                            "source": r.metadata.get("source_path", r.metadata.get("source", "")),
                        }
                        for r in final_results
                    ],
                }, elapsed_ms=_elapsed)

            return RerankResult(
                results=final_results,
                used_fallback=False,
                reranker_type=self._reranker_type,
                original_order=results[:],
            )

        except Exception as e:
            logger.warning(f"Reranking failed, using fallback: {e}")

            if self.config.fallback_on_error:
                # 失败时按原顺序返回
                fallback_results = []
                for result in results[:effective_top_k]:
                    fallback_results.append(RetrievalResult(
                        chunk_id=result.chunk_id,
                        score=result.score,
                        text=result.text,
                        metadata={
                            **result.metadata,
                            "reranked": False,
                            "rerank_fallback": True,
                        },
                    ))

                return RerankResult(
                    results=fallback_results,
                    used_fallback=True,
                    fallback_reason=str(e),
                    reranker_type=self._reranker_type,
                    original_order=results[:],
                )
            else:
                raise RerankError(f"Reranking failed and fallback disabled: {e}") from e

    @property
    def reranker_type(self) -> str:
        """返回已识别的底层重排类型名称。

        输入：无额外参数，使用实例保存的状态。
        """
        return self._reranker_type

    @property
    def is_enabled(self) -> bool:
        """返回配置已开启且底层不是 NoneReranker 的判断结果。

        输入：无额外参数，使用实例保存的状态。
        """
        return self.config.enabled and not isinstance(self._reranker, NoneReranker)


def create_core_reranker(
    settings: Settings,
    reranker: Optional[BaseReranker] = None,
) -> CoreReranker:
    """根据设置和可选的底层实现创建并返回 CoreReranker。

    输入：
        settings：应用配置。
        reranker：可注入的底层重排器。
    """
    return CoreReranker(settings=settings, reranker=reranker)
