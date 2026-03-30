import os
from datetime import datetime
from typing import List

from furniture.benchmark.core.config import BenchmarkConfig
from furniture.benchmark.core.types import TaskResult
from furniture.benchmark.evaluation.evaluator import BenchmarkEvaluator
from furniture.benchmark.utils.experiment_logger import ExperimentLogger
from furniture.script_agent import DisassemblyVlmAgent
from furniture.vlm_benchmark import _get_all_furniture_names, _run_one


class FurnitureBenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.config.validate()
        self.agent = DisassemblyVlmAgent(
            model=self.config.agent.model,
            base_url=self.config.agent.base_url,
            api_key_env=self.config.agent.api_key_env,
            reasoning_effort=self.config.agent.reasoning_effort,
        )
        self.evaluator = BenchmarkEvaluator()
        run_tag = self.config.runner.run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger = ExperimentLogger(
            log_dir=self.config.runner.log_dir,
            experiment_name=self.config.runner.experiment_name,
            run_tag=run_tag,
        )

    def _resolve_targets(self) -> List[str]:
        if self.config.task.all_targets:
            return _get_all_furniture_names(self.config.task.assets_path)
        if self.config.task.target:
            return [self.config.task.target]
        return list(self.config.task.targets)

    def run(self) -> dict:
        targets = self._resolve_targets()
        all_results: List[TaskResult] = []
        base_out = os.path.join(self.logger.run_dir, "runs")
        os.makedirs(base_out, exist_ok=True)
        for run_idx in range(1, int(self.config.runner.num_runs) + 1):
            run_out = os.path.join(base_out, f"run_{run_idx}")
            for name in targets:
                try:
                    payload = _run_one(
                        agent=self.agent,
                        furniture_name=name,
                        base_dir=self.config.task.base_dir,
                        generate=bool(self.config.task.auto_generate),
                        out_root=run_out,
                        run_tag=self.logger.run_tag + "_" + str(self.config.agent.reasoning_effort),
                        mode=str(self.config.task.mode),
                        multi_round=bool(self.config.task.multi_round),
                        max_steps=int(self.config.task.max_steps),
                    )
                    all_results.append(
                        TaskResult(
                            furniture_name=name,
                            success=True,
                            payload=payload,
                            metrics=payload.get("metrics", {}),
                            run_index=run_idx,
                        )
                    )
                except (Exception, SystemExit) as e:
                    all_results.append(
                        TaskResult(
                            furniture_name=name,
                            success=False,
                            error=str(e),
                            run_index=run_idx,
                        )
                    )

        summary = self.evaluator.evaluate(all_results)
        if self.config.output.save_jsonl:
            self.logger.save_jsonl("results.jsonl", self.evaluator.to_json_rows(all_results))
        if self.config.output.save_summary:
            self.logger.save_json("summary.json", summary)
            self.logger.save_json("config.snapshot.json", self.config.to_dict())
        summary["run_dir"] = self.logger.run_dir
        return summary
