"""Deterministic CPU gloo multi-rank DDP test for KurvaPerceptionNet."""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from models.contracts import BackboneConfig
from models.losses import KurvaMultiTaskLoss
from models.mobilenetv4_bifpn import KurvaPerceptionNet


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(100 + rank)
        base_model = KurvaPerceptionNet(BackboneConfig(pretrained=False))
        if base_model.film is not None:
            base_model.film.requires_grad_(False)
        model = DDP(base_model, find_unused_parameters=True)
        criterion = KurvaMultiTaskLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        model.train()
        for _step in range(3):
            x = torch.randn(2, 6, 64, 64)
            gt = torch.zeros(2, 11, 64, 64)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss, _ = criterion(pred, gt)
            loss.backward()
            optimizer.step()
            assert torch.isfinite(loss)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_multirank_ddp_three_consecutive_steps() -> None:
    """Verify 2-rank gloo DDP executes 3 consecutive steps with zero reduction errors."""
    port = _find_free_port()
    mp.spawn(_ddp_worker, args=(2, port), nprocs=2, join=True)


def test_kurva_net_no_unused_trainable_params_without_film() -> None:
    """Verify all trainable parameters receive gradients when FiLM is frozen."""
    model = KurvaPerceptionNet(BackboneConfig(pretrained=False))
    if model.film is not None:
        model.film.requires_grad_(False)
    x = torch.randn(2, 6, 64, 64)
    gt = torch.zeros(2, 11, 64, 64)
    pred = model(x)
    loss, _ = KurvaMultiTaskLoss()(pred, gt)
    loss.backward()
    unused_trainable = [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]
    assert unused_trainable == []
