import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

try:
    import yaml
except Exception:
    yaml = None


@dataclass
class RunnerConfig:
    experiment_name: str = "furniture_vlm_benchmark"
    log_dir: str = "logs"
    run_tag: Optional[str] = None
    num_runs: int = 1


@dataclass
class AgentConfig:
    model: str = "doubao-seed-2-0-pro-260215"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    api_key_env: str = "ARK_API_KEY"
    reasoning_effort: str = "high"


@dataclass
class TaskConfig:
    target: Optional[str] = None
    targets: List[str] = field(default_factory=list)
    all_targets: bool = False
    assets_path: str = ""
    base_dir: str = "render_image"
    mode: str = "disassembly"
    auto_generate: bool = True
    multi_round: bool = False
    max_steps: int = 20


@dataclass
class OutputConfig:
    save_jsonl: bool = True
    save_summary: bool = True


@dataclass
class BenchmarkConfig:
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> None:
        choose = int(bool(self.task.target)) + int(bool(self.task.targets)) + int(bool(self.task.all_targets))
        if choose != 1:
            raise ValueError("task.target / task.targets / task.all_targets 必须且只能设置一个")
        if not self.task.assets_path:
            self.task.assets_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "env",
                "models",
                "assets",
                "objects",
            )
        if self.task.assets_path and not os.path.isabs(self.task.assets_path):
            self.task.assets_path = os.path.abspath(self.task.assets_path)
        if self.task.base_dir and not os.path.isabs(self.task.base_dir):
            self.task.base_dir = os.path.abspath(self.task.base_dir)
        if self.runner.log_dir and not os.path.isabs(self.runner.log_dir):
            self.runner.log_dir = os.path.abspath(self.runner.log_dir)
        if self.task.mode not in ("disassembly", "graph_once"):
            raise ValueError("task.mode 仅支持 disassembly 或 graph_once")
        if self.task.max_steps <= 0:
            raise ValueError("task.max_steps 必须大于 0")
        if self.runner.num_runs <= 0:
            raise ValueError("runner.num_runs 必须大于 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


def _merge_dataclass(dc_obj, values: Dict[str, Any]):
    for k, v in values.items():
        if hasattr(dc_obj, k):
            setattr(dc_obj, k, v)


def _parse_scalar(raw: str):
    t = raw.strip()
    if t == "":
        return ""
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        return t[1:-1]
    lo = t.lower()
    if lo == "true":
        return True
    if lo == "false":
        return False
    if lo in ("null", "none"):
        return None
    if t.startswith("[") and t.endswith("]"):
        inner = t[1:-1].strip()
        if inner == "":
            return []
        return [_parse_scalar(x.strip()) for x in inner.split(",")]
    try:
        if "." in t:
            return float(t)
        return int(t)
    except Exception:
        return t


def _simple_yaml_load(text: str) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    stack = [(0, root)]
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()
        while len(stack) > 1 and indent < stack[-1][0]:
            stack.pop()
        if ":" not in content:
            continue
        key, value = content.split(":", 1)
        key = key.strip()
        value = value.strip()
        current = stack[-1][1]
        if value == "":
            node = {}
            current[key] = node
            stack.append((indent + 2, node))
        else:
            current[key] = _parse_scalar(value)
    return root


def load_config(path: str) -> BenchmarkConfig:
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    if yaml is not None:
        data = yaml.safe_load(txt) or {}
    else:
        data = _simple_yaml_load(txt)
    cfg = BenchmarkConfig()
    if isinstance(data.get("runner"), dict):
        _merge_dataclass(cfg.runner, data["runner"])
    if isinstance(data.get("agent"), dict):
        _merge_dataclass(cfg.agent, data["agent"])
    if isinstance(data.get("task"), dict):
        _merge_dataclass(cfg.task, data["task"])
    if isinstance(data.get("output"), dict):
        _merge_dataclass(cfg.output, data["output"])
    cfg.validate()
    return cfg
