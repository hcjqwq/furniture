from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class TaskResult:
    furniture_name: str
    success: bool
    payload: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    run_index: int = 0

