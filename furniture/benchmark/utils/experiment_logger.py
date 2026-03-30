import json
import os
from datetime import datetime
from typing import Any, Dict


class ExperimentLogger:
    def __init__(self, log_dir: str, experiment_name: str, run_tag: str = ""):
        tag = run_tag if run_tag else datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_tag = tag
        self.run_dir = os.path.join(log_dir, f"{experiment_name}_{tag}")
        os.makedirs(self.run_dir, exist_ok=True)

    def save_json(self, name: str, payload: Dict[str, Any]) -> str:
        path = os.path.join(self.run_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path

    def save_jsonl(self, name: str, rows):
        path = os.path.join(self.run_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path

