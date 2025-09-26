"""ReplicaNorm-Q core implementation and utilities."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.distributed as dist

from .quantization import stochastic_quantize


@dataclass
class ReplicaNormQConfig:
    bits: int = 8
    tau: float = 4.0
    mode: str = "tensor"  # supported: "tensor", "channel", "group"
    eps: float = 1e-6
    use_error_feedback: bool = True
    ema_decay: float | None = None
    outlier_ratio: float = 0.0  # fraction of elements to bypass quantization
    group_size: int | None = None

    def validate(self) -> None:
        if self.bits < 2:
            raise ValueError("bits must be >= 2")
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.mode not in {"tensor", "channel", "group"}:
            raise ValueError(f"Unsupported ReplicaNorm-Q mode: {self.mode}")
        if not 0.0 <= self.outlier_ratio < 1.0:
            raise ValueError("outlier_ratio must be in [0, 1)")
        if self.ema_decay is not None and not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if self.mode == "group" and self.group_size is not None and self.group_size <= 0:
            raise ValueError("group_size must be positive when using group mode")


@dataclass
class _GroupStatMeta:
    num_groups: int
    group_size: int
    rest_shape: Tuple[int, ...]
    target_shape: torch.Size


class _ReplicaNormQState:
    def __init__(self, config: ReplicaNormQConfig, world_size: int, param_metadata: Dict[int, Tuple[str, torch.Size]]):
        self.config = config
        self.world_size = world_size
        self.param_metadata = param_metadata
        self.error_feedback: Dict[int, torch.Tensor] = {}
        self.ema_mu: Dict[int, torch.Tensor] = {}
        self.ema_sigma: Dict[int, torch.Tensor] = {}

    def __call__(self, state, bucket):
        tensor = bucket.get_tensor()
        fp_tensor = tensor.to(torch.float32)
        params = bucket.get_model_params_for_bucket()

        offset = 0
        output = tensor.new_empty(tensor.numel())

        for param in params:
            param_id = id(param)
            name, shape = self.param_metadata[param_id]
            numel = param.numel()
            grad_view = fp_tensor.narrow(0, offset, numel).view(shape)
            processed = self._apply_rnq(param_id, grad_view, name).to(tensor.dtype)
            output[offset : offset + numel] = processed.reshape(-1)
            offset += numel

        fut = torch.futures.Future()
        fut.set_result(output.view_as(tensor))
        return fut

    def _apply_rnq(self, param_id: int, grad: torch.Tensor, name: str) -> torch.Tensor:
        cfg = self.config
        grad_fp32 = grad.to(torch.float32)

        if cfg.use_error_feedback:
            buf = self.error_feedback.get(param_id)
            if buf is None:
                buf = torch.zeros_like(grad_fp32)
                self.error_feedback[param_id] = buf
            grad_fp32 = grad_fp32 + buf

        group_meta = None
        local_sum = None
        local_sq_sum = None
        if cfg.mode == "group":
            stats = self._group_statistics(grad_fp32)
            if stats is not None:
                local_sum, local_sq_sum, elem_count, group_meta = stats

        if group_meta is None:
            reduced_dims = self._reduction_dims(grad_fp32)
            elem_count = self._elements_per_stat(grad_fp32.shape, reduced_dims)
            local_sum = grad_fp32.sum(dim=reduced_dims, keepdim=True)
            local_sq_sum = (grad_fp32 * grad_fp32).sum(dim=reduced_dims, keepdim=True)
        stats = torch.stack([local_sum, local_sq_sum], dim=-1).contiguous()
        dist.all_reduce(stats)

        total_count = elem_count * float(self.world_size)
        mu = stats[..., 0] / total_count
        second_moment = stats[..., 1] / total_count
        var = torch.clamp(second_moment - mu * mu, min=0.0)
        sigma = torch.sqrt(var + cfg.eps)

        if group_meta is not None:
            mu = self._expand_group_stat(mu, group_meta)
            sigma = self._expand_group_stat(sigma, group_meta)

        mu, sigma = self._apply_ema(param_id, mu, sigma)

        g_hat = (grad_fp32 - mu) / sigma
        g_hat = torch.clamp(g_hat, min=-cfg.tau, max=cfg.tau)

        bypass_mask = None
        if cfg.outlier_ratio > 0.0:
            g_hat, bypass_mask = self._apply_outlier_bypass(g_hat, cfg.outlier_ratio)

        _, dequant = stochastic_quantize(g_hat, cfg.bits, cfg.tau)

        if bypass_mask is not None:
            dequant = torch.where(bypass_mask, g_hat, dequant)

        if cfg.use_error_feedback:
            residual = (g_hat - dequant).detach()
            self.error_feedback[param_id].copy_(residual)

        dist.all_reduce(dequant)
        dequant /= float(self.world_size)

        g_rec = sigma * dequant + mu
        return g_rec.to(grad.dtype)

    def _apply_ema(self, param_id: int, mu: torch.Tensor, sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        decay = self.config.ema_decay
        if decay is None:
            return mu, sigma
        if param_id not in self.ema_mu:
            self.ema_mu[param_id] = mu.detach()
            self.ema_sigma[param_id] = sigma.detach()
        else:
            self.ema_mu[param_id] = decay * self.ema_mu[param_id] + (1.0 - decay) * mu.detach()
            self.ema_sigma[param_id] = decay * self.ema_sigma[param_id] + (1.0 - decay) * sigma.detach()
        return self.ema_mu[param_id], self.ema_sigma[param_id]

    @staticmethod
    def _elements_per_stat(shape: torch.Size, reduced_dims: Tuple[int, ...]) -> float:
        count = 1
        for axis, size in enumerate(shape):
            if axis in reduced_dims:
                count *= int(size)
        return float(max(count, 1))

    def _reduction_dims(self, tensor: torch.Tensor) -> Tuple[int, ...]:
        if tensor.ndim == 0:
            return (0,)
        if self.config.mode == "tensor" or tensor.ndim == 1:
            return tuple(range(tensor.ndim))
        return tuple(range(1, tensor.ndim))

    @staticmethod
    def _apply_outlier_bypass(g_hat: torch.Tensor, ratio: float) -> Tuple[torch.Tensor, torch.Tensor | None]:
        flat = g_hat.view(-1)
        k = int(math.ceil(flat.numel() * ratio))
        if k <= 0:
            return g_hat, None
        k = min(k, flat.numel())
        _, idx = torch.topk(flat.abs(), k, sorted=False)
        mask = torch.zeros_like(flat, dtype=torch.bool)
        mask[idx] = True
        return g_hat, mask.view_as(g_hat)

    def _group_statistics(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, _GroupStatMeta] | None:
        if tensor.ndim == 0 or tensor.shape[0] == 0:
            return None

        channels = int(tensor.shape[0])
        if channels <= 0:
            return None

        group_size = self.config.group_size or 32
        group_size = max(1, min(group_size, channels))
        if channels % group_size != 0:
            group_size = math.gcd(channels, group_size)
            if group_size == 0:
                group_size = channels
        num_groups = max(channels // group_size, 1)
        if channels % group_size != 0:
            return None

        rest_shape = tuple(int(dim) for dim in tensor.shape[1:])
        target_shape = tensor.shape
        grouped = tensor.reshape(num_groups, group_size, *rest_shape)
        reduce_dims = tuple(range(1, grouped.ndim))
        local_sum = grouped.sum(dim=reduce_dims, keepdim=True)
        local_sq_sum = (grouped * grouped).sum(dim=reduce_dims, keepdim=True)

        elem_count = float(group_size)
        for dim in rest_shape:
            elem_count *= float(max(dim, 1))

        meta = _GroupStatMeta(num_groups=num_groups, group_size=group_size, rest_shape=rest_shape, target_shape=target_shape)
        return local_sum, local_sq_sum, elem_count, meta

    @staticmethod
    def _expand_group_stat(stat: torch.Tensor, meta: _GroupStatMeta) -> torch.Tensor:
        expected_dims = 1 + 1 + len(meta.rest_shape)
        if stat.ndim != expected_dims:
            stat = stat.view(meta.num_groups, 1, *([1] * len(meta.rest_shape)))
        expanded = stat.expand(meta.num_groups, meta.group_size, *meta.rest_shape)
        return expanded.reshape(meta.target_shape)


def register_replica_norm_q(ddp_module: torch.nn.parallel.DistributedDataParallel, config: ReplicaNormQConfig) -> None:
    """Attach ReplicaNorm-Q communication hook to a DDP module."""
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before registering ReplicaNorm-Q")

    config.validate()
    world_size = dist.get_world_size()
    metadata = {id(param): (name, param.shape) for name, param in ddp_module.module.named_parameters() if param.requires_grad}
    state = _ReplicaNormQState(config=config, world_size=world_size, param_metadata=metadata)
    ddp_module.register_comm_hook(state, state)
