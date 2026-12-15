"""Continuous readout helpers for the independent Deep Lie A-adapt variant.

The original representation uses rounded table indices.  This module keeps
the learned tables and Lie matrices, but replaces table selection with
periodic angular interpolation, bilinear location interpolation, and a
circular interpolation of the location-direction generators.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def periodic_linear_table(table: Tensor, coordinate: Tensor, period: int) -> Tensor:
    """Linearly interpolate a table on a periodic coordinate in [0, period)."""
    if table.ndim != 2 or table.shape[0] < period:
        raise ValueError("periodic table must have at least period rows")
    coordinate = torch.remainder(coordinate, float(period))
    left = torch.floor(coordinate).long()
    alpha = (coordinate - left.to(coordinate.dtype)).unsqueeze(-1)
    right = (left + 1) % period
    return (1.0 - alpha) * table[left] + alpha * table[right]


def bilinear_table(table: Tensor, coordinate: Tensor) -> Tensor:
    """Bilinearly interpolate a [X, Y, H] table, clamping at its boundary."""
    if table.ndim != 3 or coordinate.ndim != 2 or coordinate.shape[-1] != 2:
        raise ValueError("expected table [X,Y,H] and coordinate [N,2]")
    x_max, y_max = table.shape[0] - 1, table.shape[1] - 1
    q = coordinate.clamp_min(0.0)
    x0 = torch.floor(q[:, 0]).long().clamp(0, max(x_max - 1, 0))
    y0 = torch.floor(q[:, 1]).long().clamp(0, max(y_max - 1, 0))
    ax = (q[:, 0] - x0.to(q.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
    ay = (q[:, 1] - y0.to(q.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
    x1 = (x0 + 1).clamp_max(x_max)
    y1 = (y0 + 1).clamp_max(y_max)
    c00 = table[x0, y0]
    c10 = table[x1, y0]
    c01 = table[x0, y1]
    c11 = table[x1, y1]
    return ((1.0 - ax) * (1.0 - ay) * c00 + ax * (1.0 - ay) * c10
            + (1.0 - ax) * ay * c01 + ax * ay * c11)


def circular_generator_interpolation(generators: Tensor, displacement: Tensor) -> tuple[Tensor, Tensor]:
    """Interpolate circular direction generators and return (matrix, distance)."""
    if generators.ndim != 3 or displacement.ndim != 2 or displacement.shape[-1] != 2:
        raise ValueError("expected generators [K,H,H] and displacement [N,2]")
    count = generators.shape[0]
    theta = torch.remainder(torch.atan2(displacement[:, 1], displacement[:, 0]), 2.0 * math.pi)
    coordinate = theta / (2.0 * math.pi) * count
    left = torch.floor(coordinate).long() % count
    alpha = (coordinate - torch.floor(coordinate)).reshape(-1, 1, 1)
    right = (left + 1) % count
    generator = (1.0 - alpha) * generators[left] + alpha * generators[right]
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    return generator, distance
