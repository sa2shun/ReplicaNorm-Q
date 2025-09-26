"""Shared utilities for ReplicaNorm-Q experiment scripts."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import torch
import torch.distributed as dist


def init_distributed(backend: str = "nccl", allow_standalone: bool = False) -> None:
    """Initialize torch.distributed using environment variables from torchrun."""
    if dist.is_initialized():
        return
    rank_env = os.environ.get("RANK")
    world_env = os.environ.get("WORLD_SIZE")
    local_env = os.environ.get("LOCAL_RANK")
    if rank_env is None or world_env is None:
        if allow_standalone:
            return
        raise RuntimeError("RANK and WORLD_SIZE must be set when launching with torchrun")
    rank = int(rank_env)
    world_size = int(world_env)
    backend = "gloo" if not torch.cuda.is_available() and backend == "nccl" else backend
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available() and local_env is not None:
        torch.cuda.set_device(int(local_env))


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def save_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=True)


@dataclass
class AverageMeter:
    name: str
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(self.count, 1)
