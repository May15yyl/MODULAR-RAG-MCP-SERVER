"""Composite evaluator that combines multiple evaluators.

This evaluator implements the Composite pattern: it holds a list of
BaseEvaluator instances, runs them all, and merges their metric
dictionaries into a single result.

Design Principles:
- Pluggable: Any BaseEvaluator can be composed.
- Config-Driven: `evaluation.backends: [ragas, custom]` drives composition.
- Observable: Logs individual evaluator successes/failures.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from src.evaluation.evaluators.base_evaluator import BaseEvaluator

logger = logging.getLogger(__name__)


class CompositeEvaluator(BaseEvaluator):
    """Evaluator that composes multiple evaluators and merges metrics.

    Each sub-evaluator is invoked with the same arguments.  Results are
    merged into a single metrics dictionary.  If two evaluators produce
    the same metric key, the later one's value wins (with a warning).

    Partial failure is tolerated: if one sub-evaluator fails, its error
    is logged and the rest still execute.

    Example::

        composite = CompositeEvaluator(evaluators=[
            CustomEvaluator(metrics=["hit_rate", "mrr"]),
            RagasEvaluator(metrics=["faithfulness"]),
        ])
        metrics = composite.evaluate(
            query="test", retrieved_chunks=[...],
            generated_answer="...", ground_truth=[...]
        )
        # metrics == {"hit_rate": 1.0, "mrr": 0.5, "faithfulness": 0.92}
    """

    def __init__(
        self,
        evaluators: Optional[Sequence[BaseEvaluator]] = None,
        settings: Any = None,
        **kwargs: Any,
    ) -> None:
        """Initialize CompositeEvaluator.

        Args:
            evaluators: Pre-built evaluator instances. If None, built from settings.
            settings: Application settings (used for config-driven composition).
            **kwargs: Additional parameters forwarded to sub-evaluators.

        Raises:
            ValueError: If no evaluators are provided and settings don't
                specify backends.
        """
        self.settings = settings
        self.kwargs = kwargs

        if evaluators is not None:
            self._evaluators: List[BaseEvaluator] = list(evaluators)
        else:
            self._evaluators = self._build_from_settings(settings, **kwargs)

        if not self._evaluators:
            raise ValueError(
                "CompositeEvaluator requires at least one sub-evaluator. "
                "Provide evaluators directly or configure "
                "'evaluation.backends' in settings.yaml."
            )

        logger.info(
            "CompositeEvaluator initialised with %d evaluator(s): %s",
            len(self._evaluators),
            [type(e).__name__ for e in self._evaluators],
        )

    @property
    def evaluators(self) -> List[BaseEvaluator]:
        """Return the list of composed evaluators."""
        return list(self._evaluators)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: List[Any],
        generated_answer: Optional[str] = None,
        ground_truth: Optional[Any] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """Run all sub-evaluators and merge their metrics.

        Args:
            query: The user query string.
            retrieved_chunks: Retrieved chunks or records.
            generated_answer: Optional generated answer text.
            ground_truth: Optional ground truth data.
            trace: Optional TraceContext for observability.
            **kwargs: Additional parameters.

        Returns:
            Merged dictionary of all metric names to float values.

        Raises:
            RuntimeError: If ALL sub-evaluators fail.
        """
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        self.last_errors = []
        merged: Dict[str, float] = {}
        errors: List[str] = []

        for evaluator in self._evaluators:
            name = type(evaluator).__name__
            try:
                metrics = evaluator.evaluate(
                    query=query,
                    retrieved_chunks=retrieved_chunks,
                    generated_answer=generated_answer,
                    ground_truth=ground_truth,
                    trace=trace,
                    **kwargs,
                )
                for key, value in metrics.items():
                    if key in merged:
                        logger.warning(
                            "Metric '%s' produced by multiple evaluators; "
                            "overwriting with value from %s",
                            key,
                            name,
                        )
                    merged[key] = value

                logger.debug(
                    "%s produced %d metric(s): %s",
                    name,
                    len(metrics),
                    list(metrics.keys()),
                )

            except Exception as exc:
                msg = f"{name} failed: {exc}"
                logger.warning(msg)
                errors.append(msg)

        if not merged and errors:
            raise RuntimeError(
                "All sub-evaluators failed:\n" + "\n".join(errors)
            )

        self.last_errors = errors
        return merged

    # ── config-driven builder ────────────────────────────────────

    @property
    def requires_relevance_labels(self):
        return any(getattr(e, "requires_relevance_labels", False) is True for e in self._evaluators)

    @property
    def metrics(self):
        return sorted({m for e in self._evaluators for m in getattr(e, "metrics", getattr(e, "_metric_names", []))})

    @staticmethod
    def _build_from_settings(settings, **kwargs):
        if settings is None or getattr(settings, "evaluation", None) is None:
            return []
        from src.evaluation.evaluators.custom_evaluator import CustomEvaluator
        from src.evaluation.evaluators.ragas_evaluator import RagasEvaluator, SUPPORTED_METRICS
        backends = getattr(settings.evaluation, "backends", None) or ["custom", "ragas"]
        requested = getattr(settings.evaluation, "metrics", []) or []
        result = []
        for name in backends:
            if name == "custom":
                result.append(CustomEvaluator(settings=settings, metrics=[m for m in requested if m in CustomEvaluator.SUPPORTED_METRICS] or ["hit_rate", "mrr"]))
            elif name == "ragas":
                result.append(RagasEvaluator(settings=settings, metrics=[m for m in requested if m in SUPPORTED_METRICS] or ["faithfulness", "answer_relevancy", "context_precision"]))
            else:
                raise ValueError("Unsupported composite evaluator backend")
        return result
