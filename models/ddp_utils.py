"""DistributedDataParallel (DDP) utilities for multi-GPU Kaggle T4x2 training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


@dataclass(frozen=True)
class DistributedContext:
    """Resolved process-group and mixed-precision configuration for the current rank."""

    rank: int
    local_rank: int
    world_size: int
    is_distributed: bool
    device: torch.device
    amp_dtype: torch.dtype
    use_amp: bool
    use_scaler: bool


def setup_distributed() -> DistributedContext:
    """Initialize torch.distributed from RANK/LOCAL_RANK/WORLD_SIZE when WORLD_SIZE > 1."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1

    if torch.cuda.is_available():
        if is_distributed:
            torch.cuda.set_device(local_rank)
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl",
                    device_id=torch.device(f"cuda:{local_rank}"),
                )
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda")

        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            return DistributedContext(
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                is_distributed=is_distributed,
                device=device,
                amp_dtype=torch.bfloat16,
                use_amp=True,
                use_scaler=False,
            )
        return DistributedContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            is_distributed=is_distributed,
            device=device,
            amp_dtype=torch.float16,
            use_amp=True,
            use_scaler=True,
        )

    if is_distributed and not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=is_distributed,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        use_amp=False,
        use_scaler=False,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    """Destroy the torch.distributed process group cleanly if initialized."""
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx: DistributedContext) -> None:
    """Synchronize all ranks when running in distributed mode."""
    if ctx.is_distributed and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(value: float, ctx: DistributedContext) -> float:
    """Average a scalar metric across all ranks."""
    if not ctx.is_distributed or not dist.is_initialized():
        return value
    tensor = torch.tensor(value, dtype=torch.float64, device=ctx.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float((tensor / ctx.world_size).item())


def wrap_ddp_model(model: torch.nn.Module, ctx: DistributedContext) -> torch.nn.Module:
    """Wrap model in DistributedDataParallel when world_size > 1."""
    if not ctx.is_distributed:
        return model
    if ctx.device.type == "cuda":
        return DDP(
            model,
            device_ids=[ctx.local_rank],
            output_device=ctx.local_rank,
            find_unused_parameters=True,
        )
    return DDP(model, find_unused_parameters=True)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap DistributedDataParallel (.module) and torch.compile (._orig_mod) wrappers."""
    inner = model.module if hasattr(model, "module") else model
    return getattr(inner, "_orig_mod", inner)


def partition_shards(
    shards: list[Path], rank: int, world_size: int
) -> tuple[list[Path], bool]:
    """Deterministically partition shards across ranks; fallback to sample-level split."""
    if world_size <= 1:
        return list(shards), False
    if len(shards) >= world_size:
        assigned = [s for i, s in enumerate(shards) if i % world_size == rank]
        return assigned, False
    return list(shards), True
