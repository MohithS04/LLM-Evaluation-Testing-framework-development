"""
LLM Evaluation & Testing Framework

A comprehensive framework for evaluating LLM-based systems with support for:
- Multiple evaluation metrics (retrieval, generation, semantic, LLM-judge)
- Test suite management
- Benchmark datasets
- A/B testing
- Reporting and visualization
"""

from app.evaluation.framework import (
    LLMEvaluator,
    TestSuite,
    TestCase,
    EvaluationResult,
    MetricType,
    EvaluationMode,
    MetricCalculator
)

from app.evaluation.advanced_metrics import AdvancedMetrics

from app.evaluation.reporting import EvaluationReporter

from app.evaluation.benchmark_manager import BenchmarkManager

__all__ = [
    "LLMEvaluator",
    "TestSuite",
    "TestCase",
    "EvaluationResult",
    "MetricType",
    "EvaluationMode",
    "MetricCalculator",
    "AdvancedMetrics",
    "EvaluationReporter",
    "BenchmarkManager"
]
