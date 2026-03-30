from dataclasses import asdict
from typing import Any, Dict, List

from furniture.benchmark.core.types import TaskResult
from furniture.benchmark.evaluation.metrics import MetricsCalculator


class BenchmarkEvaluator:
    def evaluate(self, results: List[TaskResult]) -> Dict[str, Any]:
        return MetricsCalculator.summarize(results)

    def to_json_rows(self, results: List[TaskResult]) -> List[Dict[str, Any]]:
        rows = []
        for r in results:
            rows.append(asdict(r))
        return rows
