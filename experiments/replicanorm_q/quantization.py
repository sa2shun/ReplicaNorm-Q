"""Quantization utilities for ReplicaNorm-Q experiments."""
from __future__ import annotations

import torch


def stochastic_quantize(values: torch.Tensor, bits: int, clip: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply symmetric stochastic quantization and return integer codes and dequantized tensor.

    Args:
        values: Tensor assumed to lie in [-clip, clip]. Processed in float32 internally.
        bits: Number of bits for signed quantization (>=2).
        clip: Symmetric clipping threshold (tau).

    Returns:
        A tuple of (codes, dequantized_values).
    """
    if bits < 2:
        raise ValueError("ReplicaNorm-Q quantization requires bits >= 2")
    if clip <= 0:
        raise ValueError("Clip must be positive")

    v = values.to(torch.float32)
    max_level = 2 ** (bits - 1) - 1
    if max_level <= 0:
        raise ValueError(f"Invalid bit-width {bits}")

    scale = clip / max_level
    scale = v.new_full((1,), scale)

    normalized = v / scale
    lower = normalized.floor()
    prob = normalized - lower
    rand = torch.rand_like(prob)
    codes = lower + (rand < prob).to(lower.dtype)
    codes = torch.clamp(codes, min=-max_level, max=max_level)

    dequantized = codes * scale
    return codes, dequantized
