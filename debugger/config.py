"""Configuration and result data structures for the inference stability harness."""

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class BenchmarkConfig:
    model_name: str = "synthetic-transformer"
    batch_size: int = 16
    seq_len: int = 32
    hidden_dim: int = 64
    num_heads: int = 4
    steps: int = 64
    precision: str = "fp16"
    seed: int = 42
    outlier_step: int = 48
    outlier_scale: float = 28.0
    backend: str = "auto"  # "auto", "torch", or "numpy"

    def __post_init__(self) -> None:
        if self.precision not in {"fp16", "fp32"}:
            raise ValueError(f"Unsupported precision: {self.precision}. Use 'fp16' or 'fp32'.")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("steps and batch_size must be positive integers.")


@dataclass
class RunResult:
    mode: str
    backend: str
    device: str
    peak_memory_mb: float
    step_memory_mb: List[float] = field(default_factory=list)
    nan_count: int = 0
    nan_steps: List[int] = field(default_factory=list)
    deterministic: bool = False
    max_abs_diff: float = 0.0
    elapsed_sec: float = 0.0
    final_checksum: float = 0.0
    notes: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
