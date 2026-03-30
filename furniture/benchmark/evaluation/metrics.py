from typing import Any, Dict, List

from furniture.benchmark.core.types import TaskResult


class MetricsCalculator:
    @staticmethod
    def summarize(results: List[TaskResult]) -> Dict[str, Any]:
        ok_results = [r for r in results if r.success and isinstance(r.metrics, dict)]
        acc_values = [r.metrics.get("accuracy") for r in ok_results if r.metrics.get("accuracy") is not None]
        judged_values = [r.metrics.get("num_judged", 0) for r in ok_results]
        correct_values = [r.metrics.get("num_correct", 0) for r in ok_results]
        same_edges = []
        extra_edges = []
        missing_edges = []
        for r in ok_results:
            gs = r.metrics.get("graph_score") if isinstance(r.metrics, dict) else None
            if not isinstance(gs, dict):
                continue
            if gs.get("score_triplet") is None:
                continue
            if gs.get("num_same_edges") is not None:
                same_edges.append(int(gs.get("num_same_edges")))
            if gs.get("num_extra_edges") is not None:
                extra_edges.append(int(gs.get("num_extra_edges")))
            if gs.get("num_missing_edges") is not None:
                missing_edges.append(int(gs.get("num_missing_edges")))
        return {
            "num_tasks": len(results),
            "num_successful_tasks": len(ok_results),
            "num_failed_tasks": len(results) - len(ok_results),
            "mean_accuracy_over_tasks": (sum(float(x) for x in acc_values) / len(acc_values)) if acc_values else None,
            "total_judged_steps": int(sum(int(x) for x in judged_values)),
            "total_correct_steps": int(sum(int(x) for x in correct_values)),
            "total_graph_same_edges": int(sum(same_edges)) if same_edges else 0,
            "total_graph_extra_edges": int(sum(extra_edges)) if extra_edges else 0,
            "total_graph_missing_edges": int(sum(missing_edges)) if missing_edges else 0,
        }
